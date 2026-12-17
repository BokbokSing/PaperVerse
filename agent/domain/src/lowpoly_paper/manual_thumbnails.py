from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from .registries import folding_symbol_registry


STEP_TITLES = {
    "cut_all_parts": "Cut all outer outlines",
    "score_folds": "Score fold lines",
    "pre_fold_facets": "Pre-fold all facets",
    "pre_curve_gores": "Pre-curve gore panels",
    "pre_fold_panels": "Pre-fold body panels",
    "glue_tray": "Glue tray side tabs",
    "fold_lid": "Fold hinged lid",
    "tuck_close": "Tuck lid into slot",
    "close_radial_fan": "Close radial fan seam",
    "attach_cap": "Attach cap",
    "glue_gores": "Glue gore side seams",
    "attach_bottom_cap": "Attach bottom cap",
    "attach_top_cap": "Attach top cap",
    "glue_body": "Glue body panels",
    "insert_stem": "Insert stem into slot",
    "attach_leaf": "Attach leaf",
    "attach_leaf_crown": "Attach leaf crown",
    "finish_top_closure": "Finish top closure",
}


SYMBOLS = {
    "cut_all_parts": ["cut"],
    "score_folds": ["score", "mountain_fold", "valley_fold"],
    "pre_fold_facets": ["mountain_fold", "valley_fold", "rotate_view"],
    "pre_curve_gores": ["valley_fold", "rotate_view"],
    "pre_fold_panels": ["valley_fold"],
    "glue_tray": ["glue"],
    "fold_lid": ["hinge_fold", "rotate_view"],
    "tuck_close": ["slot_insert"],
    "close_radial_fan": ["glue", "rotate_view"],
    "attach_cap": ["glue", "turn_over"],
    "glue_gores": ["glue"],
    "attach_bottom_cap": ["glue", "turn_over"],
    "attach_top_cap": ["glue", "final_closure"],
    "glue_body": ["glue"],
    "insert_stem": ["slot_insert"],
    "attach_leaf": ["glue"],
    "attach_leaf_crown": ["glue", "turn_over"],
    "finish_top_closure": ["final_closure"],
}


def build_pattern_assembly_plan(pattern_graph: dict[str, Any]) -> dict[str, Any]:
    steps = []
    known_symbols = set(folding_symbol_registry())
    template = pattern_graph.get("manual_template") or ["cut_all_parts"]
    for index, operation in enumerate(template, 1):
        symbols = SYMBOLS.get(operation, [])
        steps.append({
            "step": index,
            "operation": operation,
            "title": STEP_TITLES.get(operation, operation.replace("_", " ").title()),
            "symbols": symbols,
            "part_ids": _parts_for_operation(pattern_graph, operation),
            "before_thumbnail": f"pattern:{pattern_graph['pattern_id']}:step:{index}:before",
            "after_thumbnail": f"pattern:{pattern_graph['pattern_id']}:step:{index}:after",
            "view_instruction": _view_instruction(operation),
            "qa_hint": _qa_hint(operation),
        })
    unknown_symbols = sorted({symbol for step in steps for symbol in step["symbols"] if symbol not in known_symbols})
    issues = []
    if not steps:
        issues.append("manual template is empty")
    issues.extend(f"manual references unknown folding symbol {symbol}" for symbol in unknown_symbols)
    return {
        "stage": "pattern_assembly_plan",
        "pattern_id": pattern_graph["pattern_id"],
        "fabrication_profile": pattern_graph.get("fabrication_profile"),
        "step_count": len(steps),
        "steps": steps,
        "line_legend": {
            "outer_cut": "solid cut line",
            "mountain_fold": "red dash-dot fold away",
            "valley_fold": "blue dashed fold toward you",
            "glue_tab_outline": "gray tab outline",
            "slot_cut": "short black insertion slot",
        },
        "qa": {
            "ok": bool(steps) and not unknown_symbols,
            "issues": issues,
            "all_steps_have_thumbnail_refs": all(step["before_thumbnail"] and step["after_thumbnail"] for step in steps),
            "known_symbol_count": len(known_symbols),
        },
    }


def write_pattern_assembly_plan(pattern_graph: dict[str, Any], path: Path) -> dict[str, Any]:
    plan = build_pattern_assembly_plan(pattern_graph)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return plan


def write_pattern_assembly_thumbnails(
    pattern_graph: dict[str, Any],
    plan: dict[str, Any],
    output_dir: Path,
    *,
    relative_prefix: str = "paper/manual_thumbnails",
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    for step in plan.get("steps", []):
        step_no = int(step.get("step", 0) or 0)
        before = output_dir / f"step_{step_no:02d}_before.svg"
        after = output_dir / f"step_{step_no:02d}_after.svg"
        before.write_text(_thumbnail_svg(pattern_graph, step, "before"), encoding="utf-8")
        after.write_text(_thumbnail_svg(pattern_graph, step, "after"), encoding="utf-8")
        step["before_thumbnail_path"] = f"{relative_prefix}/step_{step_no:02d}_before.svg"
        step["after_thumbnail_path"] = f"{relative_prefix}/step_{step_no:02d}_after.svg"
    plan.setdefault("qa", {})["thumbnail_files_written"] = len(plan.get("steps", [])) * 2
    plan["qa"]["all_thumbnail_files_written"] = bool(plan.get("steps"))
    return plan


def _parts_for_operation(pattern_graph: dict[str, Any], operation: str) -> list[str]:
    part_ids = [item["id"] for item in pattern_graph.get("parts", [])]
    if operation in {"cut_all_parts", "score_folds"}:
        return part_ids
    if "cap" in operation:
        return [part for part in part_ids if "cap" in part or "crown" in part]
    if "stem" in operation:
        return [part for part in part_ids if "stem" in part]
    if "leaf" in operation:
        return [part for part in part_ids if "leaf" in part or "crown" in part]
    if "lid" in operation or "tuck" in operation:
        return [part for part in part_ids if "lid" in part or "tray" in part]
    if "gore" in operation or "body" in operation or "panel" in operation:
        return [part for part in part_ids if "body" in part or "gore" in part or "panel" in part]
    return part_ids[:1]


def _view_instruction(operation: str) -> str:
    if operation in {"attach_bottom_cap", "attach_top_cap", "attach_cap", "attach_leaf_crown"}:
        return "rotate or turn over before gluing the cap/ring"
    if operation in {"pre_curve_gores", "pre_fold_facets"}:
        return "curve or rotate the piece while checking seam labels"
    if operation in {"tuck_close", "finish_top_closure"}:
        return "check final closure access before applying glue"
    return "keep printed labels visible until the step is complete"


def _qa_hint(operation: str) -> str:
    if operation.startswith("attach"):
        return "matching labels must meet before glue sets"
    if operation.startswith("pre_"):
        return "crease lightly first, then sharpen after dry fit"
    if operation in {"tuck_close", "finish_top_closure"}:
        return "dry fit the final seam before gluing"
    return "do not cut dashed fold or score lines"


def _thumbnail_svg(pattern_graph: dict[str, Any], step: dict[str, Any], moment: str) -> str:
    title = f"Step {step.get('step')}: {step.get('title', '')}"
    symbols = step.get("symbols", [])
    parts = ", ".join(step.get("part_ids", [])[:3]) or pattern_graph.get("pattern_id", "part")
    color = "#0f766e" if moment == "after" else "#a15c07"
    symbol_text = " / ".join(symbols) if symbols else "inspect"
    return "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="180" height="118" viewBox="0 0 180 118">',
        '<rect x="0" y="0" width="180" height="118" fill="#ffffff" stroke="#c8d2d7"/>',
        f'<text x="10" y="17" font-family="sans-serif" font-size="10" font-weight="700" fill="#172026">{escape(title)}</text>',
        f'<text x="10" y="32" font-family="sans-serif" font-size="7" fill="#60717a">{escape(moment.upper())} · {escape(parts)}</text>',
        f'<path d="{_shape_path(moment)}" fill="{color}" fill-opacity="0.16" stroke="{color}" stroke-width="2"/>',
        f'<path d="M 44 76 L 82 76 L 82 44" fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="5 3"/>',
        '<path d="M 82 44 l -5 9 M 82 44 l -9 4" fill="none" stroke="#172026" stroke-width="1.5"/>',
        f'<text x="10" y="106" font-family="sans-serif" font-size="8" fill="#172026">{escape(symbol_text)}</text>',
        "</svg>",
    ])


def _shape_path(moment: str) -> str:
    if moment == "after":
        return "M 105 40 L 145 54 L 135 88 L 96 86 L 86 56 Z"
    return "M 100 46 L 142 46 L 142 82 L 100 82 Z"
