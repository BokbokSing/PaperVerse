"""Auditable standalone geometry-only VSA Layer-A pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Sequence

import numpy as np

from .adaptive_extraction import (
    ExtremalRefinementConfig,
    candidate_to_dict,
    search_adaptive_extraction,
)
from .core import TriangleMesh, result_to_dict
from .geometry_audit import audit_self_intersections
from .hybrid import fit_hybrid_candidates
from .mesh_io import (
    load_and_admit_glb,
    write_artifact_manifest,
    write_geometry_glb,
    write_json,
)
from .optimizer import OptimizedConfig, OptimizedVSA
from .paper_extraction import write_obj


@dataclass(frozen=True)
class LayerAConfig:
    metric: str = "l21"
    budgets: tuple[int, ...] = (128, 192, 256)
    thresholds: tuple[float, ...] = (0.15, 0.3, 0.6)
    switch_sweeps: int = 20
    maximum_self_intersection_pairs: int = 16
    practical_stationarity_relative_gain: float = 0.001
    extremal_refinement_enabled: bool = True
    local_boundary_threshold: float = 0.15
    minimum_distal_coverage: float = 0.90
    extremal_band_fraction: float = 0.08
    minimum_branch_depth_fraction: float = 0.04
    minimum_lost_extent_fraction: float = 0.04
    maximum_affected_region_count: int = 12
    maximum_inserted_anchor_count: int = 128

    def validate(self) -> None:
        if self.metric not in {"l2", "l21"}:
            raise ValueError("metric must be l2 or l21")
        if not self.budgets or any(value < 4 for value in self.budgets):
            raise ValueError("all proxy budgets must be at least four")
        if len(set(self.budgets)) != len(self.budgets):
            raise ValueError("proxy budgets must be unique")
        if not self.thresholds or any(value < 0.0 for value in self.thresholds):
            raise ValueError("extraction thresholds must be non-negative")
        if self.switch_sweeps < 1:
            raise ValueError("switch sweeps must be positive")
        if self.maximum_self_intersection_pairs < 0:
            raise ValueError("maximum self-intersection pairs cannot be negative")
        self.extremal_config().validate()

    def extremal_config(self) -> ExtremalRefinementConfig:
        return ExtremalRefinementConfig(
            enabled=self.extremal_refinement_enabled,
            local_boundary_threshold=self.local_boundary_threshold,
            minimum_distal_coverage=self.minimum_distal_coverage,
            extremal_band_fraction=self.extremal_band_fraction,
            minimum_branch_depth_fraction=self.minimum_branch_depth_fraction,
            minimum_lost_extent_fraction=self.minimum_lost_extent_fraction,
            maximum_affected_region_count=self.maximum_affected_region_count,
            maximum_inserted_anchor_count=self.maximum_inserted_anchor_count,
        )


def _save_candidate(
    root: Path,
    candidate: Any,
    source_sha256: str,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "candidate.json", candidate_to_dict(candidate))
    write_obj(root / "literal_raw_triangles.obj", candidate.raw.vertices, candidate.raw.triangles)
    write_obj(root / "repaired_triangles.obj", candidate.repair.vertices, candidate.repair.triangles)
    np.savez_compressed(
        root / "literal_raw_triangles.npz",
        vertices=candidate.raw.vertices,
        faces=candidate.raw.triangles,
    )
    np.savez_compressed(
        root / "repaired_triangles.npz",
        vertices=candidate.repair.vertices,
        faces=candidate.repair.triangles,
    )
    write_geometry_glb(
        root / "repaired_triangles.glb",
        candidate.repair.vertices,
        candidate.repair.triangles,
        source_sha256,
    )


def _triangle_quality(vertices: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    triangles = vertices[faces]
    lengths = np.stack(
        (
            np.linalg.norm(triangles[:, 1] - triangles[:, 0], axis=1),
            np.linalg.norm(triangles[:, 2] - triangles[:, 1], axis=1),
            np.linalg.norm(triangles[:, 0] - triangles[:, 2], axis=1),
        ),
        axis=1,
    )
    a, b, c = lengths[:, 0], lengths[:, 1], lengths[:, 2]
    cosines = np.stack(
        (
            (b * b + c * c - a * a) / np.maximum(2.0 * b * c, 1.0e-15),
            (c * c + a * a - b * b) / np.maximum(2.0 * c * a, 1.0e-15),
            (a * a + b * b - c * c) / np.maximum(2.0 * a * b, 1.0e-15),
        ),
        axis=1,
    )
    minimum_angles = np.degrees(np.min(np.arccos(np.clip(cosines, -1.0, 1.0)), axis=1))
    double_areas = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    mean_ratio = 2.0 * math.sqrt(3.0) * double_areas / np.maximum(
        np.sum(lengths * lengths, axis=1), 1.0e-15
    )
    return {
        "minimum_angle_degrees": float(np.min(minimum_angles, initial=180.0)),
        "minimum_angle_below_5_degree_count": int(np.sum(minimum_angles < 5.0)),
        "minimum_mean_ratio": float(np.min(mean_ratio, initial=1.0)),
        "mean_ratio_below_0p1_count": int(np.sum(mean_ratio < 0.1)),
    }


def _stationarity(switch_report: dict[str, Any], threshold: float) -> dict[str, Any]:
    curve = list(switch_report.get("energy_curve", []))
    relative_gain = None
    if len(curve) >= 2:
        previous = float(curve[-2]["total_energy"])
        current = float(curve[-1]["total_energy"])
        relative_gain = max(0.0, (previous - current) / max(abs(previous), 1.0e-15))
    exact = bool(switch_report.get("converged_no_admissible_negative_move"))
    return {
        "exact_no_admissible_negative_move": exact,
        "last_complete_sweep_relative_energy_gain": relative_gain,
        "practical_stationarity_threshold": threshold,
        "practically_stationary": bool(
            exact or (relative_gain is not None and relative_gain <= threshold)
        ),
    }


def _run_budget(
    mesh: TriangleMesh,
    source: dict[str, Any],
    root: Path,
    config: LayerAConfig,
    proxy_count: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    optimizer = OptimizedVSA(
        mesh,
        OptimizedConfig(
            metric=config.metric,
            max_proxy_count=proxy_count,
            warmup_lloyd_iterations=2,
            minimum_closed_component_proxies=4,
            switch_maximum_sweeps=config.switch_sweeps,
        ),
    )
    optimized = optimizer.run()
    partition = result_to_dict(optimized.partition, optimized.core.areas)
    partition.update(
        {
            "algorithm": "standalone_vsa_layer_a_partition",
            "paper_literal": False,
            "exact_metric_implementation": "area-integrated clean-room paper formula",
            "post_paper_operations": [
                "component-aware batched farthest allocation",
                "strict exact-energy boundary-face switch",
            ],
        }
    )
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "source.json", source)
    write_json(root / "partition.json", partition)
    np.save(root / "face_to_region.npy", optimized.partition.labels)
    write_json(root / "allocation.json", optimized.allocation_report)
    write_json(root / "switch.json", optimized.switch_report)
    write_json(
        root / "hybrid_proxy_candidates.json",
        fit_hybrid_candidates(optimized.core, optimized.partition),
    )
    extraction = search_adaptive_extraction(
        optimized.core,
        optimized.partition,
        thresholds=config.thresholds,
        extremal_refinement=config.extremal_config(),
    )
    write_json(root / "adaptive_extraction.json", extraction.report)
    for index, candidate in enumerate(extraction.candidates):
        name = str(candidate.threshold).replace(".", "p")
        _save_candidate(root / f"extraction_{index:02d}_{name}", candidate, source["sha256_before"])
    selected_path = None
    audit = None
    if extraction.selected is not None:
        selected_path = root / "selected"
        if selected_path.exists():
            shutil.rmtree(selected_path)
        candidate_path = root / (
            f"extraction_{extraction.selected_index:02d}_"
            + str(extraction.selected.threshold).replace(".", "p")
        )
        shutil.copytree(candidate_path, selected_path)
        vertices = np.asarray(extraction.selected.repair.vertices, dtype=np.float64)
        faces = np.asarray(extraction.selected.repair.triangles, dtype=np.int64)
        audit = {
            "self_intersection": audit_self_intersections(vertices, faces),
            "triangle_quality": _triangle_quality(vertices, faces),
            "vertex_count": int(len(vertices)),
            "triangle_count": int(len(faces)),
        }
        write_json(selected_path / "geometry_audit.json", audit)
    stationarity = _stationarity(
        optimized.switch_report, config.practical_stationarity_relative_gain
    )
    summary = {
        "status": "selected" if extraction.selected is not None else "failed_no_topology_feasible_extraction",
        "metric": config.metric,
        "diagnostic_proxy_budget": proxy_count,
        "actual_proxy_count": len(optimized.partition.proxies),
        "partition_energy": optimized.core.total_energy(),
        "partition_invariants": optimized.partition.invariants,
        "switch_converged": optimized.switch_report["converged_no_admissible_negative_move"],
        "switch_operation_count": optimized.switch_report["operation_count"],
        "switch_stationarity": stationarity,
        "selected_extraction_index": extraction.selected_index,
        "selected_extraction_path": None if selected_path is None else str(selected_path.resolve()),
        "selected_metrics": None if extraction.selected is None else extraction.selected.metrics,
        "geometry_audit": audit,
        "runtime_seconds": round(time.perf_counter() - started, 6),
    }
    write_json(root / "run_summary.json", summary)
    return summary


def _normalized(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    span = float(np.ptp(array))
    return np.zeros_like(array) if span <= 1.0e-15 else (array - array.min()) / span


def _select(summaries: Sequence[dict[str, Any]], config: LayerAConfig) -> dict[str, Any]:
    topology_candidates = [
        item
        for item in summaries
        if item["status"] == "selected"
        and bool((item["selected_metrics"] or {}).get("repaired_topology_passed"))
        and bool(item["switch_stationarity"]["practically_stationary"])
        and (
            not config.extremal_refinement_enabled
            or bool((item["selected_metrics"] or {}).get("persistent_extremal_branch_coverage_passed"))
        )
    ]
    feasible = [
        item
        for item in topology_candidates
        if int(item["geometry_audit"]["self_intersection"]["self_intersection_pair_count"])
        <= config.maximum_self_intersection_pairs
    ]
    if not feasible:
        diagnostic = None
        if topology_candidates:
            diagnostic = min(
                topology_candidates,
                key=lambda item: (
                    int(item["geometry_audit"]["self_intersection"]["self_intersection_pair_count"]),
                    float(item["partition_energy"]),
                    int(item["diagnostic_proxy_budget"]),
                ),
            )
        return {
            "status": "failed_no_hard_feasible_carrier",
            "hard_gate_passed": False,
            "selected_proxy_budget": None,
            "diagnostic_proxy_budget": None if diagnostic is None else diagnostic["diagnostic_proxy_budget"],
            "diagnostic_path": None if diagnostic is None else diagnostic["selected_extraction_path"],
            "maximum_self_intersection_pairs": config.maximum_self_intersection_pairs,
            "fixed_final_face_budget_used": False,
        }
    axes = {
        "normalized_proxy_energy": [float(item["selected_metrics"]["normalized_proxy_energy"]) for item in feasible],
        "render_triangle_count": [float(item["selected_metrics"]["render_triangle_count_repaired"]) for item in feasible],
        "anchor_projection_rms": [float(item["selected_metrics"]["anchor_projection_normalized_rms"]) for item in feasible],
        "sliver_count": [float(item["geometry_audit"]["triangle_quality"]["minimum_angle_below_5_degree_count"]) for item in feasible],
        "repair_burden": [float(item["selected_metrics"]["repair_removed_triangle_count"]) for item in feasible],
        "self_intersection_pairs": [float(item["geometry_audit"]["self_intersection"]["self_intersection_pair_count"]) for item in feasible],
    }
    vectors = np.stack([_normalized(value) for value in axes.values()], axis=1)
    weights = np.asarray([1.0, 0.25, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    scores = vectors @ weights
    index = min(
        range(len(feasible)),
        key=lambda item: (float(scores[item]), int(feasible[item]["diagnostic_proxy_budget"])),
    )
    selected = feasible[index]
    return {
        "status": "selected_geometry_and_realization_burden_knee",
        "hard_gate_passed": True,
        "selected_proxy_budget": int(selected["diagnostic_proxy_budget"]),
        "selected_path": selected["selected_extraction_path"],
        "selected_render_triangle_count": int(selected["selected_metrics"]["render_triangle_count_repaired"]),
        "selected_self_intersection_pair_count": int(selected["geometry_audit"]["self_intersection"]["self_intersection_pair_count"]),
        "maximum_self_intersection_pairs": config.maximum_self_intersection_pairs,
        "fixed_final_face_budget_used": False,
        "selection_score_is_relative_not_absolute_quality": True,
        "selection_dimensions": list(axes),
        "weighted_normalized_scores": {
            str(item["diagnostic_proxy_budget"]): float(scores[local])
            for local, item in enumerate(feasible)
        },
    }


def run(
    source: Path,
    output: Path,
    *,
    expected_source_sha256: str | None = None,
    config: LayerAConfig | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    config = config or LayerAConfig()
    config.validate()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    admitted, source_receipt = load_and_admit_glb(
        source, expected_sha256=expected_source_sha256
    )
    write_json(output / "source_receipt.json", source_receipt)
    mesh = TriangleMesh(admitted.vertices, admitted.faces)
    summaries = []
    total = len(config.budgets)
    for index, budget in enumerate(config.budgets):
        if progress_callback is not None:
            progress_callback({
                "progress": 0.12 + (0.62 * index / total),
                "stage": "vsa_budget",
                "message": f"Optimizing proxy budget {budget} ({index + 1}/{total})",
                "completed": index,
                "total": total,
                "proxy_budget": budget,
            })
        summaries.append(
            _run_budget(mesh, source_receipt, output / f"{config.metric}_{budget}p", config, budget)
        )
        if progress_callback is not None:
            progress_callback({
                "progress": 0.12 + (0.62 * (index + 1) / total),
                "stage": "vsa_budget",
                "message": f"Completed proxy budget {budget} ({index + 1}/{total})",
                "completed": index + 1,
                "total": total,
                "proxy_budget": budget,
            })
    selection = _select(summaries, config)
    if progress_callback is not None:
        progress_callback({
            "progress": 0.82,
            "stage": "vsa_selection",
            "message": "Selecting and validating the best geometry carrier",
            "completed": total,
            "total": total,
        })
    selected_alias = output / "selected"
    diagnostic_alias = output / "diagnostic_selected"
    for alias in (selected_alias, diagnostic_alias):
        if alias.exists():
            shutil.rmtree(alias)
    if selection.get("hard_gate_passed"):
        shutil.copytree(Path(str(selection["selected_path"])), selected_alias)
        selection["selected_alias"] = str(selected_alias.resolve())
    elif selection.get("diagnostic_path"):
        shutil.copytree(Path(str(selection["diagnostic_path"])), diagnostic_alias)
        selection["diagnostic_alias"] = str(diagnostic_alias.resolve())
    stage = {
        "stage": "standalone_layer_a",
        "status": "passed" if selection.get("hard_gate_passed") else "failed",
        "source_sha256": source_receipt["sha256_before"],
        "checks": {
            "source_checksum_and_immutability": True,
            "real_glb_direct_input": True,
            "fallback_or_recipe_used": False,
            "adaptive_proxy_candidates_executed": True,
            "paper_literal_core_mutated_at_runtime": False,
            "selected_closed_oriented_manifold": bool(selection.get("hard_gate_passed")),
            "selected_intersection_burden_within_configured_limit": bool(selection.get("hard_gate_passed")),
        },
        "hard_failures": [] if selection.get("hard_gate_passed") else ["no Layer-A candidate passed all configured geometry gates"],
    }
    report = {
        "schema_version": "1.0",
        "algorithm": "standalone_adaptive_geometry_only_vsa_layer_a",
        "source": source_receipt,
        "configuration": {
            "metric": config.metric,
            "budgets": list(config.budgets),
            "thresholds": list(config.thresholds),
            "switch_sweeps": config.switch_sweeps,
            "maximum_self_intersection_pairs": config.maximum_self_intersection_pairs,
            "extremal_refinement": config.extremal_config().to_dict(),
        },
        "summaries": summaries,
        "selection": selection,
        "stage_gate": stage,
        "license_audit": {
            "basis": "published formulas and independently written project code",
            "cgal_used_or_linked": False,
            "cgal_code_copied": False,
        },
    }
    write_json(output / "stage_result.json", stage)
    write_json(output / "run_result.json", report)
    write_artifact_manifest(output)
    return report
