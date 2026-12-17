from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .mesh import write_obj
from .primitive_generators import build_primitive_mesh, combine_meshes


def optimize_primitive_graph(
    recipe: dict[str, Any] | None,
    segments: dict[str, Any],
    semantic_parts: dict[str, Any],
    primitive_graph: dict[str, Any],
    reports_dir: Path,
) -> dict[str, Any]:
    candidate = copy.deepcopy(primitive_graph)
    report = {
        "stage": "primitive_optimization",
        "algorithm": "recipe-anchor-debug-loop-v1",
        "attempted": False,
        "applied": False,
        "reason": "",
        "candidate_graph": "",
        "notes": [],
    }
    if not recipe or recipe.get("category") != "animal":
        report["reason"] = "not_animal_recipe"
        _write_report(reports_dir, report)
        return primitive_graph

    parts = semantic_parts.get("parts", [])
    used_segments = {part.get("segment_id") for part in parts if part.get("segment_id")}
    if len(parts) < 3 or len(used_segments) != 1:
        report["reason"] = "semantic_segments_not_degraded_to_single_segment"
        _write_report(reports_dir, report)
        return primitive_graph

    report["attempted"] = True
    if recipe.get("id") == "rabbit":
        _apply_rabbit_anchor_layout(candidate)
        report["applied"] = True
        report["reason"] = "animal_single_segment_recipe_anchor_layout_applied"
        report["candidate_graph"] = "reports/primitive_graph_optimized_candidate.json"
        report["notes"].append(
            "This is a development-loop fallback for visual debugging. Product quality must still fail until part-aware semantic evidence is available."
        )
    else:
        report["reason"] = "animal_recipe_has_no_anchor_layout_yet"
    candidate["optimization"] = report
    _write_report(reports_dir, report)
    if report["applied"]:
        (reports_dir / "primitive_graph_optimized_candidate.json").write_text(json.dumps(candidate, ensure_ascii=False, indent=2), encoding="utf-8")
    return primitive_graph


def write_optimized_candidate_mesh(reports_dir: Path, output_obj: Path) -> dict[str, Any] | None:
    candidate_path = reports_dir / "primitive_graph_optimized_candidate.json"
    if not candidate_path.exists():
        return None
    graph = json.loads(candidate_path.read_text(encoding="utf-8"))
    meshes = [build_primitive_mesh(node) for node in graph.get("nodes", [])]
    mesh = combine_meshes(meshes)
    output_obj.parent.mkdir(parents=True, exist_ok=True)
    write_obj(mesh, output_obj)
    report = {
        "stage": "primitive_optimization",
        "candidate_mesh": output_obj.as_posix(),
        "source_graph": "reports/primitive_graph_optimized_candidate.json",
        "status": "debug_candidate_written",
        "mesh": mesh.validation_report(),
        "note": "Development-only optimized candidate. It does not replace product-gate semantic evidence.",
    }
    (reports_dir / "primitive_optimized_candidate_quality.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _apply_rabbit_anchor_layout(graph: dict[str, Any]) -> None:
    source = graph.get("source_bbox", {})
    dims = source.get("dimensions", [1.0, 1.0, 1.0])
    center = source.get("center", [0.0, 0.0, 0.0])
    scale = max(float(max(dims)), 0.2)
    cx, cy, cz = [float(v) for v in center]
    anchors = {
        "body": {
            "center": [cx - scale * 0.10, cy, cz - scale * 0.05],
            "width": scale * 0.72,
            "depth": scale * 0.42,
            "height": scale * 0.48,
        },
        "head": {
            "center": [cx + scale * 0.33, cy - scale * 0.03, cz + scale * 0.19],
            "width": scale * 0.38,
            "depth": scale * 0.32,
            "height": scale * 0.36,
        },
        "ears": {
            "center": [cx + scale * 0.25, cy - scale * 0.04, cz + scale * 0.63],
            "width": scale * 0.12,
            "depth": scale * 0.46,
            "height": scale * 0.018,
            "plane": "xz",
            "count": 2,
            "spacing": scale * 0.16,
        },
        "eyes": {
            "center": [cx + scale * 0.46, cy - scale * 0.18, cz + scale * 0.25],
            "width": scale * 0.045,
            "depth": scale * 0.045,
            "height": scale * 0.012,
            "plane": "xz",
            "count": 2,
            "spacing": scale * 0.08,
        },
        "tail": {
            "center": [cx - scale * 0.48, cy + scale * 0.02, cz + scale * 0.02],
            "width": scale * 0.20,
            "depth": scale * 0.20,
            "height": scale * 0.16,
        },
    }
    for node in graph.get("nodes", []):
        part_id = node.get("part_id")
        if part_id not in anchors:
            continue
        params = node.setdefault("parameters", {})
        params.update(anchors[part_id])
        params["bbox"] = _bbox(params["center"], [params["width"], params["depth"], params["height"]])
        params["estimated_from"] = "recipe_anchor_layout_v1_after_single_segment_degradation"
        params["optimization_note"] = "debug fallback only; does not satisfy semantic evidence gate"


def _bbox(center: list[float], dims: list[float]) -> dict[str, list[float]]:
    lo = [center[i] - dims[i] / 2 for i in range(3)]
    hi = [center[i] + dims[i] / 2 for i in range(3)]
    return {
        "min": [round(v, 6) for v in lo],
        "max": [round(v, 6) for v in hi],
        "dimensions": [round(v, 6) for v in dims],
    }


def _write_report(reports_dir: Path, report: dict[str, Any]) -> None:
    (reports_dir / "primitive_optimization_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
