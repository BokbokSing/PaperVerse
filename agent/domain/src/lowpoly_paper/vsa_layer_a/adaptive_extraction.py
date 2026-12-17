#!/usr/bin/env python3
"""Independent extraction-complexity search over one optimized VSA partition."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .paper_extraction import (
    LiteralExtractionResult,
    PaperLiteralExtractor,
    extraction_to_dict,
)
from .core import PaperVSA, VSAResult, _round
from .repair import (
    RepairResult,
    repair_literal_surface,
    repair_to_dict,
)


@dataclass
class ExtractionCandidate:
    threshold: float
    raw: LiteralExtractionResult
    repair: RepairResult
    metrics: dict[str, Any]
    extremal_refinement: dict[str, Any]


@dataclass
class AdaptiveExtractionResult:
    candidates: list[ExtractionCandidate]
    selected_index: int | None
    report: dict[str, Any]

    @property
    def selected(self) -> ExtractionCandidate | None:
        return None if self.selected_index is None else self.candidates[self.selected_index]


@dataclass(frozen=True)
class ExtremalRefinementConfig:
    """Geometry-only local refinement controls for the optimized A adapter."""

    enabled: bool = False
    local_boundary_threshold: float = 0.15
    minimum_distal_coverage: float = 0.90
    extremal_band_fraction: float = 0.08
    minimum_branch_depth_fraction: float = 0.04
    minimum_lost_extent_fraction: float = 0.04
    maximum_affected_region_count: int = 12
    maximum_inserted_anchor_count: int = 128

    @classmethod
    def from_value(
        cls, value: "ExtremalRefinementConfig | Mapping[str, Any] | None"
    ) -> "ExtremalRefinementConfig":
        if value is None:
            return cls()
        if isinstance(value, cls):
            value.validate()
            return value
        result = cls(
            enabled=bool(value.get("enabled", False)),
            local_boundary_threshold=float(
                value.get("local_boundary_threshold", 0.15)
            ),
            minimum_distal_coverage=float(
                value.get("minimum_distal_coverage", 0.90)
            ),
            extremal_band_fraction=float(value.get("extremal_band_fraction", 0.08)),
            minimum_branch_depth_fraction=float(
                value.get("minimum_branch_depth_fraction", 0.04)
            ),
            minimum_lost_extent_fraction=float(
                value.get("minimum_lost_extent_fraction", 0.04)
            ),
            maximum_affected_region_count=int(
                value.get("maximum_affected_region_count", 12)
            ),
            maximum_inserted_anchor_count=int(
                value.get("maximum_inserted_anchor_count", 128)
            ),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not 0.0 <= self.local_boundary_threshold:
            raise ValueError("local boundary threshold must be non-negative")
        for name, value in (
            ("minimum_distal_coverage", self.minimum_distal_coverage),
            ("extremal_band_fraction", self.extremal_band_fraction),
            ("minimum_branch_depth_fraction", self.minimum_branch_depth_fraction),
            ("minimum_lost_extent_fraction", self.minimum_lost_extent_fraction),
        ):
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must lie in (0, 1)")
        if self.maximum_affected_region_count < 2:
            raise ValueError("maximum affected region count must be at least two")
        if self.maximum_inserted_anchor_count < 1:
            raise ValueError("maximum inserted anchor count must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "local_boundary_threshold": self.local_boundary_threshold,
            "minimum_distal_coverage": self.minimum_distal_coverage,
            "extremal_band_fraction": self.extremal_band_fraction,
            "minimum_branch_depth_fraction": self.minimum_branch_depth_fraction,
            "minimum_lost_extent_fraction": self.minimum_lost_extent_fraction,
            "maximum_affected_region_count": self.maximum_affected_region_count,
            "maximum_inserted_anchor_count": self.maximum_inserted_anchor_count,
        }


def _arc_key(arc: Mapping[str, Any]) -> str:
    pair = tuple(int(value) for value in arc["region_pair"])
    return f"{pair[0]}:{pair[1]}:{int(arc['component_id'])}"


def audit_extremal_arc_coverage(
    vertices: np.ndarray,
    boundary_arcs: Sequence[Mapping[str, Any]],
    config: ExtremalRefinementConfig,
    *,
    required_arc_keys: Sequence[str] | None = None,
    required_directions: Mapping[str, Sequence[Sequence[float]]] | None = None,
) -> dict[str, Any]:
    """Measure intrinsic source-support depth represented by boundary anchors.

    The support direction is defined by geometry: the whole-mesh centroid to
    the boundary path point with maximum Euclidean deviation from the endpoint
    chord. The scale is four RMS radii about that centroid. Both constructions
    are invariant to translation and orthogonal rotation. A required key and
    direction list freezes the coarse detector's failures so a refined result
    cannot pass merely by changing its anchor set.
    """

    points = np.asarray(vertices, dtype=np.float64)
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    normalization_scale = max(
        4.0 * float(np.sqrt(np.mean(np.einsum("ij,ij->i", centered, centered)))),
        1.0e-15,
    )
    required = None if required_arc_keys is None else set(required_arc_keys)
    records = []
    for arc in boundary_arcs:
        key = _arc_key(arc)
        if required is not None and key not in required:
            continue
        path_ids = np.asarray(arc["source_vertex_path"], dtype=np.int64)
        anchor_ids = np.asarray(arc["anchor_source_vertices"], dtype=np.int64)
        if len(path_ids) < 3 or len(anchor_ids) < 2:
            continue
        path = points[path_ids]
        anchors = points[anchor_ids]
        endpoints = path[[0, -1]]
        chord = endpoints[1] - endpoints[0]
        chord_squared = float(np.dot(chord, chord))
        if chord_squared <= 1.0e-30:
            continue
        along = np.clip(
            np.einsum("ij,j->i", path - endpoints[0], chord) / chord_squared,
            0.0,
            1.0,
        )
        chord_projection = endpoints[0] + along[:, None] * chord
        chord_deviation = np.linalg.norm(path - chord_projection, axis=1)
        intrinsic_tip_index = int(np.argmax(chord_deviation))
        intrinsic_tip = path[intrinsic_tip_index]
        requested = list((required_directions or {}).get(key, ()))
        if required is not None and requested:
            support = np.asarray(requested[0], dtype=np.float64)
            support_source = "frozen_coarse_intrinsic_support_direction"
        else:
            support = intrinsic_tip - centroid
            support_source = "mesh_centroid_to_maximum_chord_deviation_tip"
        support_norm = float(np.linalg.norm(support))
        if support_norm <= 1.0e-15:
            records.append(
                {
                    "arc_key": key,
                    "region_pair": [int(value) for value in arc["region_pair"]],
                    "component_id": int(arc["component_id"]),
                    "source_vertex_count": int(len(path_ids)),
                    "anchor_source_vertex_count": int(len(anchor_ids)),
                    "minimum_distal_coverage": 0.0,
                    "worst_direction": None,
                    "failed": required is not None,
                    "failed_directions": [],
                    "diagnostic": "degenerate_intrinsic_support_direction",
                }
            )
            continue
        support /= support_norm
        path_coordinate = np.einsum("ij,j->i", path - centroid, support)
        anchor_coordinate = np.einsum("ij,j->i", anchors - centroid, support)
        endpoint_coordinate = np.einsum("ij,j->i", endpoints - centroid, support)
        source_tip = float(np.max(path_coordinate))
        root = float(np.min(endpoint_coordinate))
        depth = source_tip - root
        depth_fraction = depth / normalization_scale
        global_tip = float(np.max(centered @ support))
        extremal_gap_fraction = max(0.0, global_tip - source_tip) / normalization_scale
        anchor_tip = float(np.max(anchor_coordinate))
        lost_extent_fraction = max(0.0, source_tip - anchor_tip) / normalization_scale
        distal_coverage = (
            1.0
            if depth <= 1.0e-15
            else float(np.clip((anchor_tip - root) / depth, 0.0, 1.0))
        )
        source_persistent = bool(
            depth_fraction >= config.minimum_branch_depth_fraction
            and extremal_gap_fraction <= config.extremal_band_fraction
        )
        significant_loss = bool(
            lost_extent_fraction >= config.minimum_lost_extent_fraction
        )
        failed = bool(
            source_persistent
            and significant_loss
            and distal_coverage < config.minimum_distal_coverage
        )
        direction_record = {
            "support_direction": [_round(float(value), 16) for value in support],
            "support_direction_source": support_source,
            "intrinsic_tip_source_vertex_id": int(path_ids[intrinsic_tip_index]),
            "maximum_chord_deviation_fraction": _round(
                float(chord_deviation[intrinsic_tip_index]) / normalization_scale,
                16,
            ),
            "source_persistent": source_persistent,
            "significant_loss": significant_loss,
            "failed": failed,
            "source_depth_fraction": _round(depth_fraction, 16),
            "global_extremal_gap_fraction": _round(extremal_gap_fraction, 16),
            "lost_extent_fraction": _round(lost_extent_fraction, 16),
            "distal_coverage": _round(distal_coverage, 16),
            "source_tip_coordinate_from_centroid": _round(source_tip, 16),
            "anchor_tip_coordinate_from_centroid": _round(anchor_tip, 16),
            "root_coordinate_from_centroid": _round(root, 16),
        }
        directions = [direction_record]
        considered = [item for item in directions if item["source_persistent"]]
        if required is not None:
            considered = directions
        if not considered:
            continue
        worst = min(
            considered,
            key=lambda item: (
                float(item["distal_coverage"]),
                -float(item["lost_extent_fraction"]),
            ),
        )
        failed_directions = [item for item in directions if item["failed"]]
        records.append(
            {
                "arc_key": key,
                "region_pair": [int(value) for value in arc["region_pair"]],
                "component_id": int(arc["component_id"]),
                "source_vertex_count": int(len(path_ids)),
                "anchor_source_vertex_count": int(len(anchor_ids)),
                "minimum_distal_coverage": _round(
                    min(float(item["distal_coverage"]) for item in considered), 16
                ),
                "worst_direction": worst,
                "failed": bool(failed_directions),
                "failed_directions": failed_directions,
            }
        )
    if required is None:
        failed_keys = sorted(item["arc_key"] for item in records if item["failed"])
    else:
        found = {item["arc_key"] for item in records}
        missing = sorted(required - found)
        failed_keys = sorted(
            {
                item["arc_key"]
                for item in records
                if item["minimum_distal_coverage"] < config.minimum_distal_coverage
            }
            | set(missing)
        )
    minimum = min(
        (float(item["minimum_distal_coverage"]) for item in records),
        default=1.0,
    )
    return {
        "method": "intrinsic_boundary_arc_support_extent_coverage",
        "normalization": "four_rms_radii_about_whole_mesh_centroid",
        "normalization_scale": _round(normalization_scale, 16),
        "parameters": config.to_dict(),
        "required_arc_keys": sorted(required or ()),
        "required_directions": {
            key: [list(value) for value in values]
            for key, values in sorted((required_directions or {}).items())
        },
        "arc_count": len(records),
        "failed_arc_keys": failed_keys,
        "failed_arc_count": len(failed_keys),
        "minimum_distal_coverage": _round(minimum, 16),
        "passed": not failed_keys,
        "arcs": records,
        "category_or_semantic_role_used": False,
        "fixed_region_id_used": False,
        "world_axis_used": False,
        "rigid_transform_invariant_by_construction": True,
    }


def _paper_arc_splits(
    extractor: PaperLiteralExtractor,
    path: Sequence[int],
    start: int,
    end: int,
    region_pair: tuple[int, int],
    threshold: float,
) -> list[dict[str, Any]]:
    if end - start <= 1:
        return []
    points = extractor.core.mesh.vertices
    point_a = points[int(path[start])]
    point_b = points[int(path[end])]
    chord = point_b - point_a
    chord_length = float(np.linalg.norm(chord))
    if chord_length <= 1.0e-15:
        return []
    interior = points[np.asarray(path[start + 1 : end], dtype=np.int64)]
    along = np.einsum("ij,j->i", interior - point_a, chord) / (
        chord_length * chord_length
    )
    projected = point_a + along[:, None] * chord
    distances = np.linalg.norm(interior - projected, axis=1)
    local_index = int(np.argmax(distances))
    maximum = float(distances[local_index])
    left, right = region_pair
    cosine = float(
        np.clip(
            np.dot(
                extractor.proxies[left].normal,
                extractor.proxies[right].normal,
            ),
            -1.0,
            1.0,
        )
    )
    normal_sine = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    criterion = maximum * normal_sine / chord_length
    if criterion <= threshold:
        return []
    split = start + 1 + local_index
    record = {
        "region_pair": [left, right],
        "source_vertex_id": int(path[split]),
        "max_distance": _round(maximum, 16),
        "normal_sine": _round(normal_sine, 16),
        "chord_length": _round(chord_length, 16),
        "criterion": _round(criterion, 16),
        "local_threshold": threshold,
    }
    return (
        [record]
        + _paper_arc_splits(
            extractor, path, start, split, region_pair, threshold
        )
        + _paper_arc_splits(extractor, path, split, end, region_pair, threshold)
    )


def collect_local_refinement_anchors(
    extractor: PaperLiteralExtractor,
    raw: LiteralExtractionResult,
    failed_arc_keys: Sequence[str],
    config: ExtremalRefinementConfig,
) -> dict[str, Any]:
    failed = set(failed_arc_keys)
    failed_arcs = [arc for arc in raw.boundary_arcs if _arc_key(arc) in failed]
    affected_regions = sorted(
        {
            int(region_id)
            for arc in failed_arcs
            for region_id in arc["region_pair"]
        }
    )
    locality_failure = len(affected_regions) > config.maximum_affected_region_count
    existing = {int(anchor.source_vertex_id) for anchor in raw.anchors}
    events = []
    considered_pairs: set[tuple[int, int]] = set()
    if not locality_failure:
        for arc in raw.boundary_arcs:
            pair = tuple(int(value) for value in arc["region_pair"])
            if not set(pair) & set(affected_regions):
                continue
            considered_pairs.add(pair)
            path = [int(value) for value in arc["source_vertex_path"]]
            anchor_vertices = [
                int(value) for value in arc["anchor_source_vertices"]
            ]
            indices = []
            cursor = 0
            for source_vertex_id in anchor_vertices:
                index = next(
                    value
                    for value in range(cursor, len(path))
                    if path[value] == source_vertex_id
                )
                indices.append(index)
                cursor = index + 1
            for start, end in zip(indices, indices[1:]):
                events.extend(
                    _paper_arc_splits(
                        extractor,
                        path,
                        start,
                        end,
                        pair,
                        config.local_boundary_threshold,
                    )
                )
    inserted = sorted(
        {int(item["source_vertex_id"]) for item in events} - existing
    )
    if len(inserted) > config.maximum_inserted_anchor_count:
        locality_failure = True
        inserted = []
    event_by_vertex = {int(item["source_vertex_id"]): item for item in events}
    return {
        "method": "failed_extremal_arc_regions_plus_one_ring_local_paper_chord_refinement",
        "failed_arc_keys": sorted(failed),
        "affected_region_ids": affected_regions,
        "affected_region_count": len(affected_regions),
        "considered_adjacent_region_pairs": [
            list(pair) for pair in sorted(considered_pairs)
        ],
        "refined_region_pairs": [
            list(pair)
            for pair in sorted(
                {
                    tuple(event_by_vertex[vertex_id]["region_pair"])
                    for vertex_id in inserted
                }
            )
        ],
        "inserted_source_vertex_ids": inserted,
        "inserted_anchor_count": len(inserted),
        "events": [event_by_vertex[vertex_id] for vertex_id in inserted],
        "locality_limit_exceeded": locality_failure,
        "unaffected_boundaries_keep_candidate_threshold": True,
        "global_threshold_lowered": False,
    }


class _LocallyRefinedPaperExtractor(PaperLiteralExtractor):
    def __init__(
        self,
        core: PaperVSA,
        result: VSAResult,
        *,
        boundary_threshold: float,
        forced_source_vertices: Sequence[int],
    ) -> None:
        super().__init__(core, result, boundary_threshold=boundary_threshold)
        self.forced_source_vertices = tuple(
            sorted(set(int(value) for value in forced_source_vertices))
        )

    def create_initial_anchors(self) -> None:
        super().create_initial_anchors()
        for source_vertex_id in self.forced_source_vertices:
            self._add_anchor(
                source_vertex_id,
                "optimized_extremal_branch_local_anchor_refinement",
            )


def _failed_direction_requirements(
    audit: Mapping[str, Any],
) -> dict[str, list[list[float]]]:
    return {
        str(arc["arc_key"]): [
            [float(value) for value in item["support_direction"]]
            for item in arc.get("failed_directions", ())
        ]
        for arc in audit.get("arcs", ())
        if arc.get("failed")
    }


def _extract_with_local_extremal_refinement(
    core: PaperVSA,
    result: VSAResult,
    threshold: float,
    config: ExtremalRefinementConfig,
) -> tuple[LiteralExtractionResult, dict[str, Any]]:
    baseline_extractor = PaperLiteralExtractor(
        core, result, boundary_threshold=threshold
    )
    baseline = baseline_extractor.extract()
    baseline_audit = audit_extremal_arc_coverage(
        core.mesh.vertices, baseline.boundary_arcs, config
    )
    failed_keys = baseline_audit["failed_arc_keys"]
    failed_directions = _failed_direction_requirements(baseline_audit)
    if not config.enabled:
        return baseline, {
            "enabled": False,
            "triggered": False,
            "parameters": config.to_dict(),
            "baseline_coverage": baseline_audit,
            "post_refinement_coverage": baseline_audit,
            "hard_gate_passed": True,
            "hard_gate_status": "not_requested",
            "paper_literal_modules_mutated": False,
        }
    local = collect_local_refinement_anchors(
        baseline_extractor, baseline, failed_keys, config
    )
    if local["locality_limit_exceeded"]:
        post = audit_extremal_arc_coverage(
            core.mesh.vertices,
            baseline.boundary_arcs,
            config,
            required_arc_keys=failed_keys,
            required_directions=failed_directions,
        )
        return baseline, {
            "enabled": True,
            "triggered": bool(failed_keys),
            "parameters": config.to_dict(),
            "baseline_coverage": baseline_audit,
            "local_refinement": local,
            "post_refinement_coverage": post,
            "hard_gate_passed": False,
            "hard_gate_status": "failed_locality_limit",
            "paper_literal_modules_mutated": False,
        }
    if local["inserted_anchor_count"]:
        refined = _LocallyRefinedPaperExtractor(
            core,
            result,
            boundary_threshold=threshold,
            forced_source_vertices=local["inserted_source_vertex_ids"],
        ).extract()
    else:
        refined = baseline
    post = audit_extremal_arc_coverage(
        core.mesh.vertices,
        refined.boundary_arcs,
        config,
        required_arc_keys=failed_keys,
        required_directions=failed_directions,
    )
    passed = bool(post["passed"])
    return refined, {
        "enabled": True,
        "triggered": bool(failed_keys),
        "parameters": config.to_dict(),
        "baseline_coverage": baseline_audit,
        "local_refinement": local,
        "post_refinement_coverage": post,
        "hard_gate_passed": passed,
        "hard_gate_status": "passed" if passed else "failed_distal_coverage",
        "paper_literal_modules_mutated": False,
        "raw_extraction_is_literal": not bool(local["inserted_anchor_count"]),
        "raw_extraction_algorithm": (
            "CAD04_Section4_with_optimized_local_extremal_anchor_seeding"
            if local["inserted_anchor_count"]
            else "CAD04_Section4_literal_no_additional_anchor"
        ),
    }


def _candidate_metrics(
    core: PaperVSA,
    result: VSAResult,
    threshold: float,
    raw: LiteralExtractionResult,
    repair: RepairResult,
    extremal_refinement: Mapping[str, Any],
) -> dict[str, Any]:
    diagonal = max(float(np.linalg.norm(np.ptp(core.mesh.vertices, axis=0))), 1.0e-15)
    source_positions = np.asarray(
        [core.mesh.vertices[item.source_vertex_id] for item in raw.anchors],
        dtype=np.float64,
    )
    projected = np.asarray([item.position for item in raw.anchors], dtype=np.float64)
    projection_distance = np.linalg.norm(source_positions - projected, axis=1) / diagonal
    origins: dict[str, int] = {}
    for anchor in raw.anchors:
        origins[anchor.origin] = origins.get(anchor.origin, 0) + 1
    proxy_energy = core.total_energy(result.labels, result.proxies)
    source_area = max(float(np.sum(core.areas)), 1.0e-15)
    post_coverage = extremal_refinement.get("post_refinement_coverage", {})
    local_refinement = extremal_refinement.get("local_refinement", {})
    return {
        "boundary_threshold": threshold,
        "proxy_count": len(result.proxies),
        "anchor_count": len(raw.anchors),
        "render_triangle_count_raw": len(raw.triangles),
        "render_triangle_count_repaired": len(repair.triangles),
        "polygon_count": len(raw.polygons),
        "triangle_per_proxy_ratio": _round(len(repair.triangles) / len(result.proxies)),
        "anchor_origin_histogram": dict(sorted(origins.items())),
        "recursive_boundary_anchor_count": origins.get("recursive_boundary_chord_refinement", 0),
        "anchor_projection_normalized_rms": _round(
            float(np.sqrt(np.mean(projection_distance * projection_distance))), 16
        ),
        "anchor_projection_normalized_p95": _round(
            float(np.percentile(projection_distance, 95)), 16
        ),
        "normalized_proxy_energy": _round(proxy_energy / source_area, 16),
        "raw_topology_passed": bool(raw.topology_report["passed"]),
        "repaired_topology_passed": bool(repair.after_topology["passed"]),
        "all_region_boundary_constraints_realized_raw": bool(
            raw.topology_report["all_region_boundary_constraints_realized"]
        ),
        "repair_removed_triangle_count": int(repair.flap_report["removed_triangle_count"]),
        "repair_orientation_contradiction_count": len(
            repair.orientation_report["parity_contradiction_edges"]
        ),
        "extremal_coverage_gate_enabled": bool(
            extremal_refinement.get("enabled", False)
        ),
        "persistent_extremal_branch_coverage_passed": bool(
            extremal_refinement.get("hard_gate_passed", False)
        ),
        "persistent_extremal_branch_count": int(
            len(post_coverage.get("required_arc_keys", ()))
        ),
        "minimum_persistent_extremal_branch_distal_coverage": _round(
            float(post_coverage.get("minimum_distal_coverage", 1.0)), 16
        ),
        "localized_extremal_anchor_count": int(
            local_refinement.get("inserted_anchor_count", 0)
        ),
        "localized_extremal_affected_region_ids": list(
            local_refinement.get("affected_region_ids", ())
        ),
    }


def _pareto_selection(candidates: Sequence[ExtractionCandidate]) -> tuple[int | None, dict[str, Any]]:
    feasible = [
        index
        for index, candidate in enumerate(candidates)
        if candidate.metrics["repaired_topology_passed"]
        and candidate.metrics["all_region_boundary_constraints_realized_raw"]
        and candidate.metrics["persistent_extremal_branch_coverage_passed"]
    ]
    if not feasible:
        return None, {
            "status": "no_topology_constraint_and_extremal_coverage_feasible_candidate",
            "feasible_candidate_indices": [],
            "pareto_candidate_indices": [],
        }
    pareto = []
    for index in feasible:
        item = candidates[index].metrics
        dominated = False
        for other_index in feasible:
            if other_index == index:
                continue
            other = candidates[other_index].metrics
            no_worse = (
                other["render_triangle_count_repaired"] <= item["render_triangle_count_repaired"]
                and other["anchor_projection_normalized_rms"]
                <= item["anchor_projection_normalized_rms"]
            )
            strictly_better = (
                other["render_triangle_count_repaired"] < item["render_triangle_count_repaired"]
                or other["anchor_projection_normalized_rms"]
                < item["anchor_projection_normalized_rms"]
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            pareto.append(index)
    counts = np.asarray(
        [candidates[index].metrics["render_triangle_count_repaired"] for index in pareto],
        dtype=np.float64,
    )
    errors = np.asarray(
        [candidates[index].metrics["anchor_projection_normalized_rms"] for index in pareto],
        dtype=np.float64,
    )

    def normalize(values: np.ndarray) -> np.ndarray:
        span = float(np.ptp(values))
        return np.zeros_like(values) if span <= 1.0e-15 else (values - values.min()) / span

    scores = normalize(counts) + normalize(errors)
    selected_local = min(
        range(len(pareto)),
        key=lambda value: (float(scores[value]), candidates[pareto[value]].threshold),
    )
    selected = pareto[selected_local]
    return selected, {
        "status": "selected_topology_feasible_pareto_knee",
        "feasible_candidate_indices": feasible,
        "pareto_candidate_indices": pareto,
        "pareto_equal_weight_normalized_scores": {
            str(index): _round(scores[local], 16) for local, index in enumerate(pareto)
        },
        "selected_candidate_index": selected,
        "selection_dimensions": [
            "repaired_render_triangle_count",
            "anchor_projection_normalized_rms",
        ],
        "fixed_final_face_budget_used": False,
    }


def search_adaptive_extraction(
    core: PaperVSA,
    result: VSAResult,
    *,
    thresholds: Sequence[float] = (0.15, 0.3, 0.6),
    extremal_refinement: ExtremalRefinementConfig | Mapping[str, Any] | None = None,
) -> AdaptiveExtractionResult:
    if not thresholds:
        raise ValueError("at least one extraction threshold is required")
    refinement_config = ExtremalRefinementConfig.from_value(extremal_refinement)
    candidates = []
    for threshold in sorted(set(float(value) for value in thresholds)):
        raw, refinement_report = _extract_with_local_extremal_refinement(
            core,
            result,
            threshold,
            refinement_config,
        )
        repair = repair_literal_surface(
            raw.vertices,
            raw.triangles,
            raw.meta_triangle_provenance,
            raw.constraint_edges,
        )
        candidates.append(
            ExtractionCandidate(
                threshold,
                raw,
                repair,
                _candidate_metrics(
                    core,
                    result,
                    threshold,
                    raw,
                    repair,
                    refinement_report,
                ),
                refinement_report,
            )
        )
    selected, selection = _pareto_selection(candidates)
    report = {
        "schema_version": "1.0",
        "algorithm": "independent_anchor_complexity_and_topology_pareto_search",
        "paper_literal_partition_mutated": False,
        "raw_extraction_algorithm": (
            "CAD04_Section4_literal_base_with_optional_optimized_local_extremal_anchor_seeding"
        ),
        "repair_algorithm": "independent_nonpaper_vsa_manifold_repair",
        "extremal_refinement": {
            "enabled": refinement_config.enabled,
            "parameters": refinement_config.to_dict(),
            "layer": "optimized_A_adapter_not_paper_literal_core",
        },
        "proxy_budget_equals_final_face_budget": False,
        "thresholds": [candidate.threshold for candidate in candidates],
        "candidates": [candidate.metrics for candidate in candidates],
        "selection": selection,
    }
    return AdaptiveExtractionResult(candidates, selected, report)


def candidate_to_dict(candidate: ExtractionCandidate) -> dict[str, Any]:
    return {
        "metrics": candidate.metrics,
        "extremal_refinement": candidate.extremal_refinement,
        "raw_extraction": extraction_to_dict(candidate.raw),
        "independent_repair": repair_to_dict(candidate.repair),
    }
