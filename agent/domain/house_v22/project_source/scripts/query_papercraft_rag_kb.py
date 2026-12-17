#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_KB = SCRIPT_DIR.parent / "data" / "papercraft_rag_kb_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query the seed papercraft RAG KB with a structured packet.")
    parser.add_argument("--kb-dir", default=str(DEFAULT_KB))
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--output", default="")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def flatten_query(query: dict[str, Any]) -> tuple[set[str], set[str], str]:
    style = query.get("style_features", {})
    tags: set[str] = set()
    templates: set[str] = set(style.get("preferred_templates", []) or [])
    archetype = style.get("archetype")
    if archetype:
        tags.add(str(archetype))
    for item in style.get("roof_type", []) or []:
        tags.add(str(item))
    if style.get("facade_detail_density") == "high":
        tags.add("dense_facade_applique")
    if style.get("needs_internal_support"):
        tags.add("internal_support_needed")
    for mass in query.get("mesh_analysis", {}).get("mass_graph", []) or []:
        if mass.get("type"):
            tags.update(str(mass["type"]).split("_"))
        if mass.get("id"):
            tags.add(str(mass["id"]))
    blob = json.dumps(query, ensure_ascii=False)
    return tags, templates, blob


def score_case(row: dict[str, Any], query_tags: set[str], query_templates: set[str], query_text: str) -> tuple[float, dict[str, float]]:
    row_tags = set(row.get("structure_tags", []) or [])
    row_templates = set(row.get("template_candidates", []) or [])
    row_text = str(row.get("retrieval_text", ""))
    q_tokens = tokens(query_text)
    r_tokens = tokens(row_text)
    tag_score = len(query_tags & row_tags) / max(1, len(query_tags | row_tags))
    template_score = len(query_templates & row_templates) / max(1, len(query_templates | row_templates))
    keyword_score = len(q_tokens & r_tokens) / max(1, min(len(q_tokens), 80))
    complexity_bonus = 0.08 if row.get("assembly_time") and "more than" in str(row.get("assembly_time")) else 0.0
    total = 0.38 * tag_score + 0.34 * template_score + 0.20 * keyword_score + complexity_bonus
    return total, {
        "tag_score": tag_score,
        "template_score": template_score,
        "keyword_score": keyword_score,
        "complexity_bonus": complexity_bonus,
    }


def select_templates(taxonomy: dict[str, Any], query_templates: set[str]) -> list[dict[str, Any]]:
    templates = taxonomy.get("templates", {})
    selected: list[dict[str, Any]] = []
    for template_id in sorted(query_templates):
        item = templates.get(template_id)
        if item:
            selected.append({"template_id": template_id, **item})
    return selected


def get_visual_summary(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = (row.get("summary") or {}).get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def visual_page_score(row: dict[str, Any], query: dict[str, Any]) -> float:
    summary = row.get("summary") or {}
    role = row.get("page_role_guess")
    style = query.get("style_features", {})
    role_score = 0.0
    if role == "part_layout_page":
        role_score = 0.18
    elif role == "assembly_step_page":
        role_score = 0.14

    line_count = get_visual_summary(row, "line_count")
    dashed_count = get_visual_summary(row, "dashed_line_count")
    dot_count = sum(get_visual_summary(row, key) for key in ("red_dot_count", "green_dot_count", "blue_dot_count"))
    tab_count = get_visual_summary(row, "glue_tab_candidate_count")
    region_count = get_visual_summary(row, "part_region_count")
    complexity = get_visual_summary(row, "visual_complexity_score")

    score = (
        role_score
        + 0.22 * complexity
        + 0.16 * min(1.0, dashed_count / 100.0)
        + 0.14 * min(1.0, line_count / 180.0)
        + 0.13 * min(1.0, dot_count / 80.0)
        + 0.11 * min(1.0, region_count / 18.0)
        + 0.08 * min(1.0, tab_count / 6.0)
    )
    if style.get("facade_detail_density") == "high":
        score += 0.08 * min(1.0, (dot_count + region_count) / 90.0)
    if style.get("needs_internal_support"):
        score += 0.06 * min(1.0, (tab_count + (1 if role == "assembly_step_page" else 0)) / 5.0)
    return min(1.0, score)


def visual_reuse_hints(row: dict[str, Any]) -> list[str]:
    summary = row.get("summary") or {}
    hints: list[str] = []
    line_count = int(summary.get("line_count", 0))
    dashed_count = int(summary.get("dashed_line_count", 0))
    dot_count = int(summary.get("red_dot_count", 0)) + int(summary.get("green_dot_count", 0)) + int(summary.get("blue_dot_count", 0))
    tab_count = int(summary.get("glue_tab_candidate_count", 0))
    region_count = int(summary.get("part_region_count", 0))
    if row.get("page_role_guess") == "assembly_step_page":
        hints.append("assembly_step_layout")
    if region_count >= 8:
        hints.append("part_region_decomposition")
    if line_count >= 80 or dashed_count >= 45:
        hints.append("cut_fold_line_style")
    if dot_count >= 25:
        hints.append("numbered_glue_connection_pattern")
    if tab_count >= 3:
        hints.append("tab_placement_pattern")
    if not hints:
        hints.append("low_complexity_reference")
    return hints


def build_visual_index(kb_dir: Path) -> tuple[Path, dict[str, list[dict[str, Any]]]]:
    visual_path = kb_dir / "visual_extraction_v1" / "visual_page_features.jsonl"
    rows = read_jsonl(visual_path)
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_case[str(row.get("contents_id", ""))].append(row)
    return visual_path, by_case


def build_part_graph_index(kb_dir: Path) -> tuple[Path, dict[str, dict[str, Any]]]:
    graph_path = kb_dir / "part_graph_candidates_v1" / "case_part_graph_summary.jsonl"
    rows = read_jsonl(graph_path)
    by_case = {str(row.get("contents_id", "")): row for row in rows}
    return graph_path, by_case


def compact_part_graph_summary(case_id: str, part_graph_index: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    row = part_graph_index.get(case_id)
    if not row:
        return None
    summary = row.get("summary") or {}
    return {
        "status": row.get("record_type", "official_pdf_part_graph_candidate_case_summary"),
        "extraction_status": "heuristic_part_graph_v1",
        "part_candidate_count": summary.get("part_candidate_count", 0),
        "associated_tab_count": summary.get("associated_tab_count", 0),
        "associated_glue_marker_count": summary.get("associated_glue_marker_count", 0),
        "graph_edge_count": summary.get("graph_edge_count", 0),
        "semantic_layer_counts": {
            key.replace("layer::", ""): value
            for key, value in summary.items()
            if str(key).startswith("layer::")
        },
        "learned_patterns": row.get("learned_patterns", []),
        "top_reference_pages": row.get("top_reference_pages", [])[:3],
        "caveats": row.get("caveats", []),
    }


def select_visual_references(
    case_id: str,
    visual_index: dict[str, list[dict[str, Any]]],
    query: dict[str, Any],
    limit: int = 4,
) -> list[dict[str, Any]]:
    rows = visual_index.get(case_id, [])
    scored = sorted(((visual_page_score(row, query), row) for row in rows), key=lambda item: item[0], reverse=True)
    references: list[dict[str, Any]] = []
    for score, row in scored[:limit]:
        summary = row.get("summary") or {}
        references.append(
            {
                "score": round(score, 4),
                "page_id": row.get("page_id"),
                "file_id": row.get("file_id"),
                "page_index": row.get("page_index"),
                "page_role_guess": row.get("page_role_guess"),
                "overlay_path": row.get("overlay_path"),
                "rendered_page_path": row.get("rendered_page_path"),
                "summary": {
                    "line_count": summary.get("line_count", 0),
                    "solid_line_count": summary.get("solid_line_count", 0),
                    "dashed_line_count": summary.get("dashed_line_count", 0),
                    "glue_dot_count": int(summary.get("red_dot_count", 0))
                    + int(summary.get("green_dot_count", 0))
                    + int(summary.get("blue_dot_count", 0)),
                    "part_region_count": summary.get("part_region_count", 0),
                    "glue_tab_candidate_count": summary.get("glue_tab_candidate_count", 0),
                    "visual_complexity_score": round(float(summary.get("visual_complexity_score", 0.0)), 4),
                },
                "reuse_hints": visual_reuse_hints(row),
            }
        )
    return references


def summarize_visual_patterns(retrieved_cases: list[dict[str, Any]]) -> dict[str, Any]:
    references = [ref for case in retrieved_cases for ref in case.get("visual_references", [])]
    if not references:
        return {
            "status": "no_visual_features_for_retrieved_cases",
            "generator_implication": "fall back to template taxonomy and case-level metadata",
        }
    avg_complexity = sum(ref["summary"]["visual_complexity_score"] for ref in references) / len(references)
    high_value_hints: dict[str, int] = defaultdict(int)
    for ref in references:
        for hint in ref.get("reuse_hints", []):
            high_value_hints[hint] += 1
    return {
        "status": "visual_features_available",
        "reference_page_count": len(references),
        "avg_visual_complexity_score": round(avg_complexity, 4),
        "common_reuse_hints": sorted(
            [{"hint": key, "count": value} for key, value in high_value_hints.items()],
            key=lambda item: item["count"],
            reverse=True,
        ),
        "generator_implication": (
            "Use these pages to choose tab density, fold/cut legend style, part grouping, "
            "and where to convert facade details into appliques instead of raw texture."
        ),
    }


def main() -> None:
    args = parse_args()
    kb_dir = Path(args.kb_dir)
    query = json.loads(Path(args.query).read_text(encoding="utf-8"))
    query_tags, query_templates, query_text = flatten_query(query)
    cases = read_jsonl(kb_dir / "case_records.jsonl")
    visual_path, visual_index = build_visual_index(kb_dir)
    part_graph_path, part_graph_index = build_part_graph_index(kb_dir)
    scored = []
    for row in cases:
        total, components = score_case(row, query_tags, query_templates, query_text)
        scored.append((total, components, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    taxonomy = json.loads((kb_dir / "template_taxonomy.json").read_text(encoding="utf-8"))
    retrieved_cases = [
        {
            "score": round(score, 4),
            "score_components": {key: round(value, 4) for key, value in components.items()},
            "contents_id": row["contents_id"],
            "title": row["title"],
            "classification": row.get("classification"),
            "structure_tags": row.get("structure_tags", []),
            "template_candidates": row.get("template_candidates", []),
            "pdfs": row.get("pdfs", []),
            "reuse_suggestion": sorted(set(row.get("template_candidates", [])) & query_templates),
            "visual_references": select_visual_references(row["contents_id"], visual_index, query),
            "official_part_graph_candidate_summary": compact_part_graph_summary(row["contents_id"], part_graph_index),
        }
        for score, components, row in scored[: args.top_k]
    ]
    result = {
        "query": {
            "tags": sorted(query_tags),
            "templates": sorted(query_templates),
        },
        "visual_feature_source": {
            "path": str(visual_path.resolve()),
            "available_case_count": len(visual_index),
            "available_page_count": sum(len(rows) for rows in visual_index.values()),
            "status": "available" if visual_index else "missing",
        },
        "part_graph_candidate_source": {
            "path": str(part_graph_path.resolve()),
            "available_case_count": len(part_graph_index),
            "status": "available" if part_graph_index else "missing",
        },
        "retrieved_cases": retrieved_cases,
        "selected_templates": select_templates(taxonomy, query_templates),
        "official_visual_pattern_summary": summarize_visual_patterns(retrieved_cases),
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
