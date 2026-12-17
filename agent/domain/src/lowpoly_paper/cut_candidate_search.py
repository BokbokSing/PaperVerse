from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_cut_candidate_reports(
    cut_plan: dict[str, Any],
    connector_plan: dict[str, Any],
    reports_dir: Path,
) -> dict[str, Any]:
    candidates = _build_candidates(cut_plan, connector_plan)
    selected = max(candidates, key=lambda item: item["score"]["total"])
    tab_report = _tab_geometry_report(selected)
    payload = {
        "stage": "cut_candidate_search",
        "algorithm": "template-tab-polygon-candidate-search-v1",
        "candidate_count": len(candidates),
        "selected_candidate_id": selected["id"],
        "candidates": candidates,
        "policy": (
            "Candidates keep the same primitive unfold templates but vary seam/tab width and final-closure bias. "
            "Tab polygons are canonical geometry for overlap and label checks, not only text labels."
        ),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "cut_candidates.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "tab_geometry_report.json").write_text(json.dumps(tab_report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"selected": selected, "cut_candidates": payload, "tab_geometry_report": tab_report}


def _build_candidates(cut_plan: dict[str, Any], connector_plan: dict[str, Any]) -> list[dict[str, Any]]:
    specs = [
        ("hidden_seam_balanced_tabs", 1.0, 0.82),
        ("compact_tabs", 0.82, 0.78),
        ("large_tabs_final_closure", 1.16, 0.88),
    ]
    return [
        _candidate(candidate_id, tab_scale, closure_score, cut_plan, connector_plan)
        for candidate_id, tab_scale, closure_score in specs
    ]


def _candidate(
    candidate_id: str,
    tab_scale: float,
    closure_score: float,
    cut_plan: dict[str, Any],
    connector_plan: dict[str, Any],
) -> dict[str, Any]:
    tabs = []
    for index, tab in enumerate(cut_plan.get("tabs", []), 1):
        width = float(tab.get("width_mm", 6.0) or 6.0) * tab_scale
        length = _tab_length(tab)
        x = 12.0 + (index - 1) * 14.0
        y = 12.0 + (index % 3) * 9.0
        polygon = [[x, y], [x + length, y], [x + length, y + width], [x, y + width]]
        tabs.append({
            "id": tab.get("id", f"T{index:03d}"),
            "connector_id": tab.get("connector_id", ""),
            "type": tab.get("type", "glue_tab"),
            "label": tab.get("label", ""),
            "mate_label": tab.get("mate_label", ""),
            "width_mm": round(width, 2),
            "length_mm": round(length, 2),
            "area_mm2": round(width * length, 2),
            "polygon": [[round(px, 3), round(py, 3)] for px, py in polygon],
        })
    label_score = _label_uniqueness_score(tabs)
    overlap_risk = _overlap_risk(tabs)
    tab_area_score = _tab_area_score(tabs)
    connector_score = 1.0 if connector_plan.get("quality", {}).get("can_claim_connector_geometry") else 0.45
    template_score = float(cut_plan.get("score", {}).get("standard_template_coverage", 0.0) or 0.0)
    total = round(
        template_score * 0.28
        + connector_score * 0.20
        + label_score * 0.18
        + tab_area_score * 0.16
        + (1.0 - overlap_risk) * 0.10
        + closure_score * 0.08,
        3,
    )
    return {
        "id": candidate_id,
        "tab_scale": round(tab_scale, 3),
        "tabs": tabs,
        "score": {
            "total": total,
            "standard_template_score": round(template_score, 3),
            "connector_geometry_score": round(connector_score, 3),
            "label_uniqueness_score": round(label_score, 3),
            "tab_area_score": round(tab_area_score, 3),
            "tab_overlap_risk": round(overlap_risk, 3),
            "final_closure_access_score": round(closure_score, 3),
            "status": "candidate" if template_score >= 1.0 and connector_score >= 0.9 else "needs_review",
        },
    }


def _tab_geometry_report(selected: dict[str, Any]) -> dict[str, Any]:
    score = selected["score"]
    return {
        "stage": "tab_geometry",
        "selected_candidate_id": selected["id"],
        "tab_count": len(selected.get("tabs", [])),
        "tabs": selected.get("tabs", []),
        "score": {
            "can_claim_tab_geometry": score["status"] == "candidate" and score["tab_overlap_risk"] <= 0.12,
            "tab_geometry_score": round(
                score["label_uniqueness_score"] * 0.30
                + score["tab_area_score"] * 0.26
                + (1.0 - score["tab_overlap_risk"]) * 0.24
                + score["final_closure_access_score"] * 0.20,
                3,
            ),
            "label_uniqueness_score": score["label_uniqueness_score"],
            "tab_area_score": score["tab_area_score"],
            "tab_overlap_risk": score["tab_overlap_risk"],
            "final_closure_access_score": score["final_closure_access_score"],
        },
    }


def _tab_length(tab: dict[str, Any]) -> float:
    tab_type = str(tab.get("type", "glue_tab"))
    if tab_type == "slot_insert":
        return 8.0
    if tab_type == "layer_stack":
        return 7.0
    if tab_type == "wrap_seam":
        return 18.0
    return 11.0


def _label_uniqueness_score(tabs: list[dict[str, Any]]) -> float:
    labels = [str(tab.get("label", "")) for tab in tabs if tab.get("label")]
    if not labels:
        return 0.0
    return len(set(labels)) / len(labels)


def _tab_area_score(tabs: list[dict[str, Any]]) -> float:
    if not tabs:
        return 1.0
    good = 0
    for tab in tabs:
        area = float(tab.get("area_mm2", 0.0) or 0.0)
        if 24.0 <= area <= 160.0:
            good += 1
    return good / len(tabs)


def _overlap_risk(tabs: list[dict[str, Any]]) -> float:
    overlaps = 0
    pairs = 0
    boxes = [_bbox(tab["polygon"]) for tab in tabs]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            pairs += 1
            if _intersects(boxes[i], boxes[j]):
                overlaps += 1
    return overlaps / max(pairs, 1)


def _bbox(points: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _intersects(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])
