from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .dieline_layers import write_dieline_graph, write_dieline_svg
from .fabrication_profiles import write_fabrication_profile
from .manual_thumbnails import write_pattern_assembly_plan
from .pattern_generators import build_pattern_graph
from .pattern_quality import evaluate_pattern_graph
from .registries import papercraft_pattern_registry

PRODUCT_PATTERN_CONFIDENCE_THRESHOLD = 0.72


def select_pattern_for_recipe(
    recipe: dict[str, Any] | None,
    primitive_graph: dict[str, Any] | None = None,
    forced_pattern_id: str | None = None,
    forced_confidence: float | None = None,
    forced_decision_type: str | None = None,
    forced_reason: str | None = None,
    selection_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    registry = papercraft_pattern_registry()
    recipe_id = recipe.get("id") if recipe else ""
    category = recipe.get("category") if recipe else ""
    strategy = recipe.get("strategy") if recipe else ""

    if forced_pattern_id:
        if forced_pattern_id not in registry:
            known = ", ".join(sorted(registry))
            raise ValueError(f"unknown forced pattern {forced_pattern_id!r}; expected one of: {known}")
        return _selection(
            recipe,
            forced_pattern_id,
            forced_confidence if forced_confidence is not None else 1.0,
            forced_decision_type or "forced",
            forced_reason or "forced pattern selected by caller",
            abstraction_loss=max(0.08, 1.0 - float(forced_confidence if forced_confidence is not None else 1.0)),
            rejected=[],
            selection_context=selection_context,
        )

    direct = {
        "cube": ("lidded_box", 0.82, "simple box recipe maps to lidded/closed box dieline"),
        "gift_box": ("lidded_box", 0.92, "gift box has direct box closure pattern"),
        "apple": ("gore_ellipsoid", 0.90, "apple maps to ellipsoid gore body with stem and leaf"),
        "strawberry": ("teardrop_panel_shell", 0.90, "strawberry maps to teardrop body panels and leaf crown"),
        "volleyball": ("gore_ball_with_caps", 0.91, "ball maps to gore panels plus top and bottom caps"),
        "gem": ("radial_gem_fan", 0.90, "low-poly gem maps to radial facet fan and cap"),
        "diamond": ("radial_gem_fan", 0.88, "diamond maps to radial facet fan and cap"),
    }
    if recipe_id in direct:
        pattern_id, confidence, reason = direct[recipe_id]
        return _selection(recipe, pattern_id, confidence, "exact_recipe", reason, 1.0 - confidence, _rejected(pattern_id), selection_context)

    if category == "fruit_vegetable":
        if recipe_id in {"pumpkin", "orange", "pear", "egg"}:
            return _selection(
                recipe,
                "gore_ellipsoid",
                0.70,
                "family_match",
                "round fruit/vegetable can use ellipsoid gore panels but surface features may be simplified",
                0.30,
                _rejected("gore_ellipsoid"),
                selection_context,
            )
        if recipe_id in {"carrot", "water_drop", "flower_bud"}:
            return _selection(
                recipe,
                "teardrop_panel_shell",
                0.68,
                "near_family_diagnostic",
                "tapered organic subject resembles teardrop shell but lacks an exact recipe pattern",
                0.42,
                _rejected("teardrop_panel_shell"),
                selection_context,
            )

    primitive_ids = _primitive_ids(recipe, primitive_graph)
    if "box" in primitive_ids:
        return _selection(
            recipe,
            "lidded_box",
            0.63,
            "primitive_fallback",
            "box primitive can be manufactured, but recipe-specific closure/detail pattern is not verified",
            0.48,
            _rejected("lidded_box"),
            selection_context,
        )
    if "oval_polyhedron" in primitive_ids:
        return _selection(
            recipe,
            "gore_ellipsoid",
            0.58,
            "primitive_fallback",
            "oval primitive can use gore panels, but semantic details are not fully matched",
            0.55,
            _rejected("gore_ellipsoid"),
            selection_context,
        )
    if {"cone", "truncated_cone"} & primitive_ids:
        return _selection(
            recipe,
            "teardrop_panel_shell",
            0.52,
            "primitive_fallback",
            "tapered primitive can use panel shell as diagnostic fallback only",
            0.62,
            _rejected("teardrop_panel_shell"),
            selection_context,
        )

    return _selection(
        recipe,
        "lidded_box",
        0.35,
        "diagnostic_fallback",
        "no sufficiently trusted pattern matched; generated pattern is for development diagnostics only",
        0.75,
        _rejected("lidded_box"),
        selection_context,
    )


def write_pattern_graph(
    recipe: dict[str, Any] | None,
    primitive_graph: dict[str, Any] | None,
    reports_dir: Path,
    pattern_id: str | None = None,
    profile_id: str | None = None,
    pattern_confidence: float | None = None,
    pattern_decision_type: str | None = None,
    pattern_reason: str | None = None,
    selection_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selection = select_pattern_for_recipe(
        recipe,
        primitive_graph,
        pattern_id,
        forced_confidence=pattern_confidence,
        forced_decision_type=pattern_decision_type,
        forced_reason=pattern_reason,
        selection_context=selection_context,
    )
    graph = build_pattern_graph(selection["selected_pattern_id"], profile_id=profile_id)
    graph["pattern_selection"] = selection
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "pattern_selection_report.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (reports_dir / "papercraft_pattern_graph.json").write_text(
        json.dumps(graph, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return graph


def write_pattern_package(
    recipe: dict[str, Any] | None,
    primitive_graph: dict[str, Any] | None,
    job_dir: Path,
    pattern_id: str | None = None,
    profile_id: str | None = None,
    pattern_confidence: float | None = None,
    pattern_decision_type: str | None = None,
    pattern_reason: str | None = None,
    selection_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reports_dir = job_dir / "reports"
    paper_dir = job_dir / "paper"
    graph = write_pattern_graph(
        recipe,
        primitive_graph,
        reports_dir,
        pattern_id=pattern_id,
        profile_id=profile_id,
        pattern_confidence=pattern_confidence,
        pattern_decision_type=pattern_decision_type,
        pattern_reason=pattern_reason,
        selection_context=selection_context,
    )
    profile = write_fabrication_profile(reports_dir / "fabrication_profile.json", graph.get("fabrication_profile"))
    dieline = write_dieline_graph(graph, reports_dir / "dieline_graph.json", graph.get("fabrication_profile"))
    write_dieline_svg(dieline, paper_dir / "pattern_layout.svg")
    manual = write_pattern_assembly_plan(graph, reports_dir / "pattern_assembly_plan.json")
    quality = evaluate_pattern_graph(graph, dieline, manual)
    (reports_dir / "pattern_quality_report.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "pattern_graph": graph,
        "fabrication_profile": profile,
        "dieline_graph": dieline,
        "assembly_plan": manual,
        "quality_report": quality,
    }


def _selection(
    recipe: dict[str, Any] | None,
    selected_pattern_id: str,
    confidence: float,
    decision_type: str,
    reason: str,
    abstraction_loss: float,
    rejected: list[dict[str, Any]],
    selection_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    confidence = round(float(confidence), 3)
    product_gate_eligible = confidence >= PRODUCT_PATTERN_CONFIDENCE_THRESHOLD and decision_type not in {
        "primitive_fallback",
        "near_family_diagnostic",
        "diagnostic_fallback",
    } and "diagnostic" not in decision_type
    return {
        "stage": "pattern_selection",
        "recipe_id": recipe.get("id") if recipe else "",
        "recipe_category": recipe.get("category") if recipe else "",
        "recipe_strategy": recipe.get("strategy") if recipe else "",
        "selected_pattern_id": selected_pattern_id,
        "decision_type": decision_type,
        "reason": reason,
        "pattern_match_confidence": confidence,
        "product_pattern_confidence_threshold": PRODUCT_PATTERN_CONFIDENCE_THRESHOLD,
        "product_gate_eligible": product_gate_eligible,
        "abstraction_coverage": round(min(0.98, max(0.0, 1.0 - abstraction_loss * 0.55)), 3),
        "abstraction_loss": round(float(abstraction_loss), 3),
        "universality_note": (
            "Abstraction coverage means the subject can be simplified into a known family. "
            "It is not the same as product quality pass rate."
        ),
        "selection_context": selection_context or {},
        "rejected_candidates": rejected,
        "diagnostics": [] if product_gate_eligible else [
            "pattern is useful for development/debug output but cannot pass the 70% product gate without stronger recipe evidence",
        ],
    }


def _rejected(selected_pattern_id: str) -> list[dict[str, Any]]:
    return [
        {"pattern_id": pattern_id, "reason": "lower semantic/primitive match for this recipe"}
        for pattern_id in sorted(papercraft_pattern_registry())
        if pattern_id != selected_pattern_id
    ][:4]


def _primitive_ids(recipe: dict[str, Any] | None, primitive_graph: dict[str, Any] | None) -> set[str]:
    ids: set[str] = set()
    if recipe:
        ids.update(part.get("primitive", "") for part in recipe.get("parts", []))
    if primitive_graph:
        ids.update(node.get("primitive", "") for node in primitive_graph.get("nodes", []))
    return {item for item in ids if item}
