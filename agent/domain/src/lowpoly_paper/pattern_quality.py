from __future__ import annotations

from typing import Any


def evaluate_pattern_graph(
    pattern_graph: dict[str, Any],
    dieline_graph: dict[str, Any] | None = None,
    assembly_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []
    selection = pattern_graph.get("pattern_selection", {})
    confidence = float(selection.get("pattern_match_confidence", 1.0))
    product_gate_eligible = bool(selection.get("product_gate_eligible", True))

    layers = {item.get("layer") for item in pattern_graph.get("dielines", [])}
    if "outer_cut" not in layers:
        issues.append("pattern has no outer_cut layer")
    if "label" not in {item.get("layer", "label") for item in pattern_graph.get("labels", [])}:
        warnings.append("labels use implicit label layer")
    if not pattern_graph.get("connectors"):
        issues.append("pattern has no connector definitions")
    if not pattern_graph.get("manual_template"):
        issues.append("pattern has no manual template")
    if not pattern_graph.get("texture", {}).get("policies"):
        warnings.append("pattern has no texture policy")

    connector_roles = {item.get("connector_role") for item in pattern_graph.get("dielines", [])}
    if pattern_graph.get("connectors") and connector_roles <= {"none"}:
        issues.append("connectors exist but no dieline connector roles are marked")

    dieline_ok = True
    if dieline_graph:
        dieline_ok = bool(dieline_graph.get("qa", {}).get("ok"))
        if not dieline_ok:
            issues.extend(f"dieline:{issue}" for issue in dieline_graph.get("qa", {}).get("issues", []))
    manual_ok = True
    if assembly_plan:
        manual_ok = bool(assembly_plan.get("qa", {}).get("ok"))
        if not manual_ok:
            issues.extend(f"manual:{issue}" for issue in assembly_plan.get("qa", {}).get("issues", []))

    score = 100
    score -= len(issues) * 12
    score -= len(warnings) * 3
    if confidence < 0.85:
        score -= int((0.85 - confidence) * 70)
    if not product_gate_eligible:
        score = min(score, 59)

    return {
        "stage": "pattern_quality",
        "pattern_id": pattern_graph["pattern_id"],
        "product_gate_eligible": product_gate_eligible,
        "pattern_match_confidence": confidence,
        "passes_pattern_quality_gate": score >= 70 and not issues and product_gate_eligible and dieline_ok and manual_ok,
        "score": max(0, min(100, score)),
        "issues": issues,
        "warnings": warnings,
        "coverage": {
            "dieline_layer_count": len(layers),
            "connector_count": len(pattern_graph.get("connectors", [])),
            "manual_step_count": len(pattern_graph.get("manual_template", [])),
            "texture_policy_count": len(pattern_graph.get("texture", {}).get("policies", [])),
        },
    }
