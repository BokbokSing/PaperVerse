from __future__ import annotations

import json
from html import escape
from pathlib import Path
from textwrap import wrap
from typing import Any


def write_assembly_plan(
    recipe: dict[str, Any] | None,
    connector_plan: dict[str, Any],
    cut_plan: dict[str, Any],
    reports_dir: Path,
    *,
    instruction_granularity: str = "standard",
) -> dict[str, Any]:
    recipe = recipe or {}
    part_ids = _ordered_part_ids(recipe)
    steps: list[dict[str, Any]] = []
    for part_id in part_ids:
        steps.append({
            "step": len(steps) + 1,
            "part_id": part_id,
            "action": "cut_and_label_part",
            "view_hint": "Keep the printed part ID visible until final closure.",
        })
    folds = [fold for fold in cut_plan.get("folds", []) if isinstance(fold, dict)]
    if instruction_granularity == "compact" and folds:
        steps.append({
            "step": len(steps) + 1,
            "part_id": "all_parts",
            "action": "score_and_prefold_all",
            "fold_count": len(folds),
            "view_hint": "Score all marked folds, then pre-fold by the printed mountain/valley symbols.",
        })
    for fold in ([] if instruction_granularity == "compact" else folds):
        if not isinstance(fold, dict):
            continue
        steps.append({
            "step": len(steps) + 1,
            "part_id": str(fold.get("part_id") or "unknown"),
            "action": "score_and_prefold",
            "fold_type": str(fold.get("type") or "fold"),
            "edge": str(fold.get("edge") or "template_fold_edges"),
            "view_hint": "Match the mountain/valley symbol before folding.",
        })
    connectors = sorted(
        (item for item in connector_plan.get("connectors", []) if isinstance(item, dict)),
        key=lambda item: (int(item.get("assembly_order") or 0), str(item.get("id") or "")),
    )
    for connector in connectors:
        labels = connector.get("labels") if isinstance(connector.get("labels"), dict) else {}
        steps.append({
            "step": len(steps) + 1,
            "part_id": str(connector.get("from_part") or "unknown"),
            "mate_part_id": str(connector.get("to_part") or "unknown"),
            "action": "join_matching_connector",
            "connector_id": str(connector.get("id") or "connector"),
            "connector_type": str(connector.get("type") or "glue_tab"),
            "primary_label": str(labels.get("primary") or ""),
            "mate_label": str(labels.get("mate") or ""),
            "view_hint": "Rotate the model and dry-fit matching labels before applying glue.",
        })
        if instruction_granularity == "detailed":
            steps.append({
                "step": len(steps) + 1,
                "part_id": str(connector.get("from_part") or "unknown"),
                "mate_part_id": str(connector.get("to_part") or "unknown"),
                "action": "verify_joint_alignment",
                "connector_id": str(connector.get("id") or "connector"),
                "view_hint": "Verify label alignment, clearance, and closure access before the next joint.",
            })
    if steps:
        steps.append({
            "step": len(steps) + 1,
            "part_id": part_ids[-1] if part_ids else "assembly",
            "action": "close_and_inspect",
            "view_hint": "Rotate through front, side, back, top, and bottom; close the final reachable seam last.",
        })
    quality = recipe.get("quality") if isinstance(recipe.get("quality"), dict) else {}
    hard_failures = [str(item) for item in quality.get("hard_failures", [])]
    claim_level = str(quality.get("claim_level") or quality.get("status") or "diagnostic")
    fabrication_ready = bool(quality.get("fabrication_ready")) and not hard_failures
    plan = {
        "schema_version": "1.0",
        "stage": "assembly_manual",
        "parameters": {"instruction_granularity": instruction_granularity},
        "recipe_id": recipe.get("id", "unknown"),
        "steps": steps,
        "connector_labels": [
            connector["labels"]
            for connector in connector_plan.get("connectors", [])
            if isinstance(connector, dict) and isinstance(connector.get("labels"), dict)
        ],
        "cut_labels": [
            str(tab["label"])
            for tab in cut_plan.get("tabs", [])
            if isinstance(tab, dict) and tab.get("label")
        ],
        "legend_required": ["cut", "mountain", "valley", "glue_tab", "slot_insert", "rotate_view"],
        "claim_level": claim_level if claim_level in {"diagnostic", "development", "fabrication_ready"} else "diagnostic",
        "fabrication_ready": fabrication_ready,
        "hard_failures": hard_failures,
        "status": "succeeded" if steps and fabrication_ready else "needs_review",
    }
    (reports_dir / "assembly_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "assembly_guide.html").write_text(_assembly_guide_html(plan), encoding="utf-8")
    (reports_dir / "assembly_guide.svg").write_text(_assembly_guide_svg(plan), encoding="utf-8")
    return plan


def _ordered_part_ids(recipe: dict[str, Any]) -> list[str]:
    ordered = [str(item) for item in recipe.get("manual_order", []) if str(item)]
    known = set(ordered)
    for part in recipe.get("parts", []):
        if not isinstance(part, dict):
            continue
        part_id = str(part.get("id") or "")
        if part_id and part_id not in known:
            ordered.append(part_id)
            known.add(part_id)
    return ordered


def _assembly_guide_html(plan: dict[str, Any]) -> str:
    status = str(plan.get("status") or "needs_review")
    banner = "FABRICATION READY" if plan.get("fabrication_ready") else "DIAGNOSTIC - HUMAN REVIEW REQUIRED"
    step_cards = "".join(_step_card(step) for step in plan.get("steps", []))
    failure_items = "".join(f"<li>{escape(str(item))}</li>" for item in plan.get("hard_failures", []))
    failures = f"<section><h2>Open quality issues</h2><ul>{failure_items}</ul></section>" if failure_items else ""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Assembly guide - {escape(str(plan.get('recipe_id') or 'papercraft'))}</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;font:15px/1.5 Arial,sans-serif;color:#172026;background:#f4f6f7}}
main{{max-width:980px;margin:auto;background:white;min-height:100vh;padding:28px}} h1{{margin:0 0 6px;font-size:28px}}
.meta{{color:#5a6870}} .banner{{margin:20px 0;padding:12px 14px;border-left:5px solid #b45309;background:#fff7ed;font-weight:700}}
.legend{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:18px 0 24px}}
.legend span{{border:1px solid #cbd5da;padding:8px;background:#fafcfc}} .cut{{border-top:3px solid #172026}}
.mountain{{border-top:3px dashed #d12b3f}} .valley{{border-top:3px dashed #2166c2}}
.steps{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}}
.step{{border:1px solid #cbd5da;padding:14px;min-height:170px}} .step-head{{display:flex;align-items:center;gap:10px}}
.number{{display:grid;place-items:center;width:30px;height:30px;background:#0f766e;color:white;font-weight:700;border-radius:50%}}
.diagram{{height:54px;margin:12px 0;border:1px solid #dbe3e6;background:#f8fafb;display:flex;align-items:center;justify-content:center;gap:12px;font-weight:700}}
.arrow{{color:#0f766e;font-size:26px}} code{{background:#edf2f4;padding:2px 5px}} footer{{margin-top:24px;border-top:1px solid #dbe3e6;padding-top:12px;color:#5a6870}}
@media(max-width:700px){{main{{padding:18px}}.steps,.legend{{grid-template-columns:1fr}}}}
</style>
</head>
<body><main>
<h1>Assembly guide</h1>
<div class="meta">Recipe <code>{escape(str(plan.get('recipe_id') or 'unknown'))}</code> · status <code>{escape(status)}</code></div>
<div class="banner">{banner}</div>
<section><h2>Line and action legend</h2><div class="legend">
<span class="cut">CUT - solid black</span><span class="mountain">MOUNTAIN - red dash</span><span class="valley">VALLEY - blue dash</span>
<span>GLUE - match identical labels</span><span>SLOT - insert before closure</span><span>ROTATE &#8635; - inspect all sides</span>
</div></section>
<section><h2>Assembly order</h2><div class="steps">{step_cards or '<p>No executable assembly steps were produced.</p>'}</div></section>
{failures}
<footer>This guide is compiled from the exact Recipe, ConnectorPlan, and CutPlan. It does not override failed geometry, semantic-part, texture, unfold, or fabrication gates.</footer>
</main></body></html>"""


def _step_card(step: dict[str, Any]) -> str:
    action = str(step.get("action") or "inspect")
    labels = {
        "cut_and_label_part": "Cut and label the part",
        "score_and_prefold": "Score and pre-fold",
        "score_and_prefold_all": "Score and pre-fold all parts",
        "join_matching_connector": "Join matching connectors",
        "verify_joint_alignment": "Verify joint alignment",
        "close_and_inspect": "Close and inspect",
    }
    part = escape(str(step.get("part_id") or "assembly"))
    mate = escape(str(step.get("mate_part_id") or ""))
    primary = escape(str(step.get("primary_label") or ""))
    mate_label = escape(str(step.get("mate_label") or ""))
    if action == "join_matching_connector":
        diagram = f"<span>{part} · {primary or 'A'}</span><span class=\"arrow\">&#8594;</span><span>{mate or part} · {mate_label or primary or 'A'}</span>"
    elif action == "score_and_prefold":
        diagram = f"<span>{part}</span><span class=\"arrow\">&#8595;</span><span>{escape(str(step.get('fold_type') or 'fold'))}</span>"
    elif action == "close_and_inspect":
        diagram = f"<span>{part}</span><span class=\"arrow\">&#8635;</span><span>front / side / back / top / bottom</span>"
    else:
        diagram = f"<span>CUT</span><span class=\"arrow\">&#8594;</span><span>{part}</span>"
    return (
        "<article class=\"step\">"
        f"<div class=\"step-head\"><span class=\"number\">{int(step.get('step') or 0)}</span><strong>{escape(labels.get(action, action.replace('_', ' ')))}</strong></div>"
        f"<div class=\"diagram\">{diagram}</div>"
        f"<p>{escape(str(step.get('view_hint') or 'Inspect alignment before continuing.'))}</p>"
        "</article>"
    )


def _assembly_guide_svg(plan: dict[str, Any]) -> str:
    steps = list(plan.get("steps", []))
    rows = max(1, (len(steps) + 1) // 2)
    failures = [str(item) for item in plan.get("hard_failures", [])]
    height = 230 + rows * 190 + (90 if failures else 0)
    banner = "FABRICATION READY" if plan.get("fabrication_ready") else "DIAGNOSTIC - HUMAN REVIEW REQUIRED"
    cards: list[str] = []
    for index, step in enumerate(steps):
        x = 40 + (index % 2) * 470
        y = 190 + (index // 2) * 190
        action = str(step.get("action") or "inspect")
        label = {
            "cut_and_label_part": "Cut and label the part",
            "score_and_prefold": "Score and pre-fold",
            "join_matching_connector": "Join matching connectors",
            "close_and_inspect": "Close and inspect",
        }.get(action, action.replace("_", " "))
        primary = str(step.get("primary_label") or "")
        mate = str(step.get("mate_label") or primary)
        if action == "join_matching_connector":
            diagram = f"{step.get('part_id', 'part')} {primary or 'A'}  ->  {step.get('mate_part_id', 'part')} {mate or 'A'}"
        elif action == "score_and_prefold":
            diagram = f"{step.get('part_id', 'part')}  ->  {step.get('fold_type', 'fold')}"
        elif action == "close_and_inspect":
            diagram = "ROTATE: front / side / back / top / bottom"
        else:
            diagram = f"CUT  ->  {step.get('part_id', 'part')}"
        hint_lines = wrap(str(step.get("view_hint") or "Inspect alignment before continuing."), width=58)[:2]
        hint = "".join(
            f'<text class="hint" x="{x + 18}" y="{y + 128 + line_index * 18}">{escape(line)}</text>'
            for line_index, line in enumerate(hint_lines)
        )
        cards.append(
            f'<rect class="card" x="{x}" y="{y}" width="430" height="168"/>'
            f'<circle class="number" cx="{x + 26}" cy="{y + 28}" r="16"/>'
            f'<text class="number-text" x="{x + 26}" y="{y + 34}">{int(step.get("step") or 0)}</text>'
            f'<text class="step-title" x="{x + 52}" y="{y + 34}">{escape(label)}</text>'
            f'<rect class="diagram" x="{x + 18}" y="{y + 56}" width="394" height="48"/>'
            f'<text class="diagram-text" x="{x + 215}" y="{y + 86}">{escape(diagram)}</text>'
            f'{hint}'
        )
    failure_text = ""
    if failures:
        failure_y = 205 + rows * 190
        failure_text = (
            f'<text class="section" x="40" y="{failure_y}">Open quality issues</text>'
            + "".join(
                f'<text class="failure" x="54" y="{failure_y + 26 + index * 18}">- {escape(value)}</text>'
                for index, value in enumerate(failures[:3])
            )
        )
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}">
<style>
.title{{font:700 30px Arial,sans-serif;fill:#172026}} .meta{{font:14px Arial,sans-serif;fill:#5a6870}}
.banner{{fill:#fff7ed;stroke:#b45309;stroke-width:2}} .banner-text{{font:700 15px Arial,sans-serif;fill:#8a3b08}}
.section{{font:700 20px Arial,sans-serif;fill:#172026}} .legend{{font:13px Arial,sans-serif;fill:#33434b}}
.cut{{stroke:#172026;stroke-width:3}} .mountain{{stroke:#d12b3f;stroke-width:3;stroke-dasharray:9 5}}
.valley{{stroke:#2166c2;stroke-width:3;stroke-dasharray:4 5}} .card{{fill:#fff;stroke:#cbd5da}}
.number{{fill:#0f766e}} .number-text{{font:700 15px Arial,sans-serif;fill:#fff;text-anchor:middle}}
.step-title{{font:700 17px Arial,sans-serif;fill:#172026}} .diagram{{fill:#f8fafb;stroke:#dbe3e6}}
.diagram-text{{font:700 14px Arial,sans-serif;fill:#0f5f59;text-anchor:middle}} .hint{{font:13px Arial,sans-serif;fill:#52636b}}
.failure{{font:13px Arial,sans-serif;fill:#9f1d2f}}
</style>
<rect width="1000" height="{height}" fill="#f4f6f7"/><rect x="20" y="20" width="960" height="{height - 40}" fill="#fff"/>
<text class="title" x="40" y="62">Assembly guide</text>
<text class="meta" x="40" y="88">Recipe {escape(str(plan.get('recipe_id') or 'unknown'))} | status {escape(str(plan.get('status') or 'needs_review'))}</text>
<rect class="banner" x="40" y="108" width="920" height="42"/><text class="banner-text" x="58" y="135">{banner}</text>
<line class="cut" x1="40" y1="174" x2="96" y2="174"/><text class="legend" x="104" y="178">CUT</text>
<line class="mountain" x1="178" y1="174" x2="234" y2="174"/><text class="legend" x="242" y="178">MOUNTAIN</text>
<line class="valley" x1="354" y1="174" x2="410" y2="174"/><text class="legend" x="418" y="178">VALLEY</text>
<text class="legend" x="535" y="178">GLUE: match labels</text><text class="legend" x="730" y="178">ROTATE: inspect all sides</text>
{''.join(cards) if cards else '<text class="failure" x="40" y="230">No executable assembly steps were produced.</text>'}
{failure_text}
</svg>'''
