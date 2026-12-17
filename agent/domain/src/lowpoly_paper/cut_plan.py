from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .cut_candidate_search import write_cut_candidate_reports
from .registries import primitive_registry


def write_cut_plan(
    recipe: dict[str, Any] | None,
    connector_plan: dict[str, Any],
    reports_dir: Path,
    primitive_graph: dict[str, Any] | None = None,
    *,
    glue_tab_width_mm: float = 6.0,
    tab_side: str = "outside",
) -> dict[str, Any]:
    recipe = recipe or {}
    primitive_graph = primitive_graph or {}
    cut_policy = recipe.get("cut_policy", {})
    templates = [_template_for_node(node) for node in primitive_graph.get("nodes", [])]
    tabs = []
    for index, connector in enumerate(connector_plan.get("connectors", []), 1):
        tabs.append({
            "id": connector["labels"]["primary"],
            "connector_id": connector["id"],
            "type": connector.get("type", "glue_tab"),
            "from_part": connector.get("from_part", ""),
            "to_part": connector.get("to_part", ""),
            "from_primitive": connector.get("from_primitive", ""),
            "to_primitive": connector.get("to_primitive", ""),
            "binding": connector.get("binding", {}),
            "width_mm": glue_tab_width_mm,
            "side": tab_side,
            "label": connector["labels"]["primary"],
            "mate_label": connector["labels"].get("mate", connector["labels"]["primary"]),
        })
    plan = {
        "stage": "cut_plan",
        "strategy": "primitive_template_guided_v1",
        "parameters": {"glue_tab_width_mm": glue_tab_width_mm, "tab_side": tab_side},
        "primitive_templates": templates,
        "protected_edges": cut_policy.get("protect", []),
        "preferred_cut_edges": cut_policy.get("prefer", []),
        "tabs": tabs,
        "folds": _folds_for_templates(templates),
        "score": {
            "overlap_risk": 0.0,
            "tab_collision_risk": 0.0,
            "front_visual_damage": 0.05 if cut_policy.get("protect") else 0.15,
            "assembly_steps": len(connector_plan.get("connectors", [])),
            "template_coverage": round(len(templates) / max(len(primitive_graph.get("nodes", [])), 1), 3),
            "standard_template_coverage": round(
                sum(1 for item in templates if item.get("standard_template_available")) / max(len(templates), 1),
                3,
            ),
            "missing_standard_templates": [
                item["part_id"] for item in templates if not item.get("standard_template_available")
            ],
            "status": "candidate" if all(item.get("standard_template_available") for item in templates) else "blocked_missing_template",
        },
    }
    candidate_reports = write_cut_candidate_reports(plan, connector_plan, reports_dir)
    selected = candidate_reports["selected"]
    tab_geometry = candidate_reports["tab_geometry_report"]
    plan["selected_cut_candidate_id"] = selected["id"]
    plan["cut_candidate_count"] = candidate_reports["cut_candidates"]["candidate_count"]
    plan["score"]["tab_geometry_score"] = tab_geometry["score"]["tab_geometry_score"]
    plan["score"]["can_claim_tab_geometry"] = tab_geometry["score"]["can_claim_tab_geometry"]
    plan["score"]["tab_overlap_risk"] = selected["score"]["tab_overlap_risk"]
    plan["score"]["final_closure_access_score"] = selected["score"]["final_closure_access_score"]
    (reports_dir / "cut_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return plan


def _template_for_node(node: dict[str, Any]) -> dict[str, Any]:
    params = node.get("parameters", {})
    primitive = node.get("primitive", "oval_polyhedron")
    template = params.get("unfold_template") or _template_name(primitive)
    standard_available = bool(template)
    return {
        "part_id": node.get("part_id", ""),
        "primitive": primitive,
        "template": template,
        "standard_template_available": standard_available,
        "dimensions": {
            "width": params.get("width"),
            "depth": params.get("depth"),
            "height": params.get("height"),
            "radius": params.get("radius"),
            "bottom_radius": params.get("bottom_radius"),
            "top_radius": params.get("top_radius"),
            "sides": params.get("sides"),
        },
        "cut_edges": _cut_edges(template),
        "fold_edges": _fold_edges(template),
    }


def _template_name(primitive: str) -> str:
    registry = primitive_registry()
    if primitive in registry:
        return str(registry[primitive].get("unfold_strategy", ""))
    return {
        "box": "box_cross",
        "prism": "side_band_and_caps",
        "cylinder": "side_band_and_caps",
        "cone": "sector_and_base",
        "truncated_cone": "ring_sector_and_caps",
        "oval_polyhedron": "faceted_patches",
        "dome": "petal_shell",
        "strip": "flat_strip",
        "leaf_plate": "flat_plate_with_center_fold",
        "flat_applique": "flat_decal",
        "layer_stack": "stacked_flat_parts",
        "base_stand": "interlocking_base",
    }.get(primitive, "")


def _cut_edges(template: str) -> list[str]:
    return {
        "box_cross": ["back_edge", "outer_cross_outline"],
        "side_band_and_caps": ["vertical_wrap_seam", "top_cap_outline", "bottom_cap_outline"],
        "sector_and_base": ["sector_radius_edge", "arc_edge", "base_circle"],
        "ring_sector_and_caps": ["inner_arc", "outer_arc", "side_seam", "cap_outlines"],
        "petal_shell": ["petal_outer_edges", "base_circle"],
        "flat_plate_with_center_fold": ["plate_outline", "slot_base"],
        "flat_decal": ["outline"],
        "stacked_flat_parts": ["layer_outlines"],
        "interlocking_base": ["cross_base_outlines", "slot_edges"],
    }.get(template, ["outer_edges"])


def _fold_edges(template: str) -> list[str]:
    return {
        "box_cross": ["face_hinges"],
        "side_band_and_caps": ["band_segment_edges", "cap_tabs"],
        "sector_and_base": ["base_tabs"],
        "ring_sector_and_caps": ["band_segment_edges", "cap_tabs"],
        "petal_shell": ["petal_ridges"],
        "flat_plate_with_center_fold": ["center_fold"],
        "stacked_flat_parts": ["optional_center_folds"],
        "interlocking_base": ["base_center_folds"],
    }.get(template, ["template_fold_edges"])


def _folds_for_templates(templates: list[dict[str, Any]]) -> list[dict[str, str]]:
    folds = []
    for template in templates:
        for edge in template.get("fold_edges", []):
            folds.append({
                "part_id": template["part_id"],
                "edge": edge,
                "type": "mountain" if edge in {"face_hinges", "band_segment_edges", "center_fold"} else "valley",
            })
    return folds
