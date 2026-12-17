#!/usr/bin/env python3
"""Sketch + RAG papercraft generator for a Sagrada-Familia-like cathedral."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_sketch_rag_papercraft import (  # noqa: E402
    BLUE,
    BRICK,
    CUT,
    FOLD,
    GLASS,
    GREEN,
    INK,
    MARGIN,
    MUTED,
    PAGE,
    PAPER,
    RED,
    TAB,
    GlueNumbers,
    add_tab,
    dashed,
    draw_header,
    font,
    make_pdf,
    make_pdf_qa_contact,
    marker,
    part_label,
    paste_fit,
    rect,
    render_pdf,
)


DEFAULT_IMAGE = Path("/var/folders/wz/ss9_lqfs4dq4dx4z8k6f7d9w0000gn/T/codex-clipboard-084704a9-45c4-4d9d-b29c-e0967c1b93aa.png")
DEFAULT_KB = ROOT / "outputs" / "papercraft_rag_kb_v1"
DEFAULT_OUTPUT = ROOT / "outputs" / "sagrada_cathedral_sketch_rag_papercraft_v1"

FONT_H1 = font(46, True)
FONT_H2 = font(30, True)
FONT_BODY = font(22)
FONT_SMALL = font(17)
FONT_TINY = font(14)

STONE = (232, 225, 207, 255)
STONE_DARK = (142, 133, 116, 255)
SHADOW = (94, 91, 84, 255)
ROOF = (191, 208, 203, 255)
GOLD = (184, 139, 62, 255)
SKY = (238, 247, 252, 255)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def line(draw: ImageDraw.ImageDraw, pts: list[tuple[int, int]], fill=INK, width: int = 5) -> None:
    if len(pts) >= 2:
        draw.line(pts, fill=fill, width=width, joint="curve")


def polygon(draw: ImageDraw.ImageDraw, pts: list[tuple[int, int]], fill=None, outline=INK, width: int = 5) -> None:
    draw.polygon(pts, fill=fill)
    line(draw, pts + [pts[0]], outline, width)


def label(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, color=RED) -> None:
    bbox = draw.textbbox((0, 0), text, font=FONT_SMALL)
    draw.rounded_rectangle((x, y, x + bbox[2] - bbox[0] + 24, y + 32), radius=12, fill=color)
    draw.text((x + 12, y + 7), text, font=FONT_SMALL, fill=PAPER)


def draw_stone_texture(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int], step: int = 38) -> None:
    x0, y0, x1, y1 = r
    for y in range(y0 + step, y1, step):
        draw.line((x0 + 6, y, x1 - 6, y), fill=(178, 169, 150, 120), width=2)
    for x in range(x0 + step, x1, step):
        draw.line((x, y0 + 6, x, y1 - 6), fill=(255, 255, 255, 75), width=1)


def draw_window_strip(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int], count: int = 9, fill=(38, 50, 55, 255)) -> None:
    x0, y0, x1, y1 = r
    rect(draw, r, (220, 225, 217, 255), STONE_DARK, 3)
    gap = max(1, (x1 - x0) // max(1, count))
    for i in range(count):
        wx = x0 + i * gap + gap // 4
        draw.rounded_rectangle((wx, y0 + 10, wx + gap // 2, y1 - 10), radius=12, fill=fill, outline=STONE_DARK, width=2)


def draw_spire(draw: ImageDraw.ImageDraw, cx: int, base_y: int, h: int, w: int, *, small: bool = False) -> list[tuple[int, int]]:
    shaft = [(cx - w // 2, base_y), (cx + w // 2, base_y), (cx + w // 3, base_y - h), (cx - w // 3, base_y - h)]
    polygon(draw, shaft, fill=STONE, outline=INK, width=4 if not small else 3)
    draw_stone_texture(draw, (cx - w // 2, base_y - h, cx + w // 2, base_y), step=42 if not small else 30)
    draw_window_strip(draw, (cx - w // 4, base_y - h + 90, cx + w // 4, base_y - 80), count=3 if not small else 2, fill=(35, 38, 36, 255))
    cap = [(cx - w // 3, base_y - h), (cx + w // 3, base_y - h), (cx, base_y - h - int(h * 0.23))]
    polygon(draw, cap, fill=(226, 209, 154, 255), outline=INK, width=4 if not small else 3)
    draw.ellipse((cx - 22, base_y - h - int(h * 0.23) - 26, cx + 22, base_y - h - int(h * 0.23) + 18), fill=GOLD, outline=INK, width=3)
    return shaft + cap


def draw_cathedral_shape(draw: ImageDraw.ImageDraw, *, numbered: bool = False) -> dict[str, Any]:
    parts: dict[str, Any] = {}
    # Main massing.
    nave = [(505, 1260), (1188, 1260), (1240, 1790), (450, 1790)]
    side_l = [(320, 1390), (520, 1320), (505, 1790), (260, 1790)]
    side_r = [(1188, 1320), (1385, 1390), (1450, 1790), (1240, 1790)]
    porch_roof = [(505, 1260), (846, 1045), (1188, 1260), (1110, 1345), (846, 1210), (580, 1345)]
    entrance = [(620, 1790), (635, 1515), (846, 1285), (1058, 1515), (1072, 1790)]
    base = [(210, 1790), (1510, 1790), (1580, 1905), (145, 1905)]
    for name, poly in [
        ("A1 central facade shell", nave),
        ("A2 left side nave shell", side_l),
        ("A3 right side nave shell", side_r),
        ("R1 triangular entrance roof", porch_roof),
    ]:
        polygon(draw, poly, fill=STONE, outline=INK, width=5)
        draw_stone_texture(draw, (min(x for x, _ in poly), min(y for _, y in poly), max(x for x, _ in poly), max(y for _, y in poly)))
        parts[name] = {"poly": poly}
    polygon(draw, entrance, fill=(78, 78, 70, 255), outline=INK, width=5)
    parts["B1 deep entrance arch"] = {"poly": entrance}
    polygon(draw, base, fill=(235, 232, 215, 255), outline=INK, width=5)
    parts["S1 display base / footprint"] = {"poly": base}

    # Towers and spires.
    tower_specs = [
        ("T1 left outer tower", 555, 1060, 620, 145),
        ("T2 left inner tower", 735, 1010, 680, 150),
        ("T3 right inner tower", 955, 1010, 680, 150),
        ("T4 right outer tower", 1135, 1060, 620, 145),
    ]
    for name, cx, by, h, w in tower_specs:
        poly = draw_spire(draw, cx, by, h, w)
        parts[name] = {"poly": poly}
    for idx, (cx, by, h, w) in enumerate([(350, 1580, 390, 76), (425, 1505, 520, 72), (1285, 1505, 520, 72), (1365, 1580, 390, 76)], start=1):
        poly = draw_spire(draw, cx, by, h, w, small=True)
        parts[f"P{idx} side pinnacle"] = {"poly": poly}

    # Facade identity details.
    draw.ellipse((785, 1125, 905, 1255), fill=(135, 180, 190, 255), outline=INK, width=4)
    parts["C1 oval rose window applique"] = {"poly": [(785, 1125), (905, 1125), (905, 1255), (785, 1255)]}
    for r in [(535, 1320, 630, 1580), (1060, 1320, 1155, 1580), (710, 1380, 780, 1705), (914, 1380, 984, 1705)]:
        draw_window_strip(draw, r, count=1, fill=(55, 59, 56, 255))
    for r in [(355, 1605, 510, 1740), (1185, 1605, 1340, 1740), (630, 1530, 790, 1775), (900, 1530, 1060, 1775)]:
        draw.rounded_rectangle(r, radius=18, fill=(210, 202, 185, 255), outline=STONE_DARK, width=3)
        draw.arc((r[0] + 12, r[1] + 10, r[2] - 12, r[1] + 140), 180, 360, fill=INK, width=3)
    parts["C2 tower window strip appliques"] = {"poly": [(520, 550), (1168, 550), (1168, 1580), (520, 1580)]}
    parts["C3 facade sculpture panels"] = {"poly": [(355, 1530), (1340, 1530), (1340, 1775), (355, 1775)]}
    parts["B2 branching buttress legs"] = {"poly": [(450, 1790), (630, 1365), (710, 1790), (990, 1790), (1070, 1365), (1240, 1790)]}
    for pts in [[(450, 1790), (630, 1365), (710, 1790)], [(990, 1790), (1070, 1365), (1240, 1790)], [(580, 1790), (846, 1210), (1110, 1790)]]:
        line(draw, pts, fill=(110, 107, 98, 255), width=10)

    # Ignore construction cranes: not included as paper parts.
    for y in [1060, 1260, 1505, 1790]:
        dashed(draw, (250, y), (1460, y), fill=(112, 125, 137, 170), width=3)

    if numbered:
        for i, (name, payload) in enumerate(parts.items(), start=1):
            poly = payload["poly"]
            x = int(sum(p[0] for p in poly) / len(poly))
            y = int(sum(p[1] for p in poly) / len(poly))
            label(draw, x - 95, y - 18, f"{i:02d} {name}", RED if name[0] in "ATRS" else BLUE)
    return parts


def draw_sketch_legend(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    draw.text((x, y), "Sketch conventions", font=FONT_H2, fill=INK)
    y += 50
    draw.line((x, y, x + 100, y), fill=INK, width=5)
    draw.text((x + 125, y - 16), "solid edge / cut candidate", font=FONT_BODY, fill=INK)
    y += 45
    dashed(draw, (x, y), (x + 100, y), width=4)
    draw.text((x + 125, y - 16), "fold / alignment seam", font=FONT_BODY, fill=INK)
    y += 45
    draw.rectangle((x, y - 22, x + 100, y + 22), fill=STONE, outline=STONE_DARK, width=3)
    draw.text((x + 125, y - 16), "stone shell / facade applique", font=FONT_BODY, fill=INK)


def make_three_view(output_dir: Path) -> Path:
    W, H = 1800, 1180
    img = Image.new("RGBA", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    d.text((60, 45), "Sagrada-style Cathedral - Papercraft Planning Views", font=FONT_H1, fill=INK)
    d.text((60, 96), "Front controls tower positions; side controls nave depth; top footprint controls base alignment.", font=FONT_BODY, fill=MUTED)
    for title, x in [("Front elevation", 70), ("Side depth", 670), ("Top footprint", 1270)]:
        d.rounded_rectangle((x, 165, x + 500, 1010), radius=18, outline=(205, 214, 226, 255), width=3, fill=PAPER)
        d.text((x + 25, 197), title, font=FONT_H2, fill=INK)
        d.line((x + 25, 240, x + 475, 240), fill=(226, 232, 240, 255), width=3)
    # Front.
    d.rectangle((205, 635, 445, 910), fill=STONE, outline=INK, width=4)
    polygon(d, [(185, 635), (325, 490), (465, 635)], fill=ROOF, outline=INK, width=4)
    for cx in [210, 285, 365, 440]:
        d.rectangle((cx - 28, 430, cx + 28, 635), fill=STONE, outline=INK, width=3)
        polygon(d, [(cx - 30, 430), (cx + 30, 430), (cx, 300)], fill=STONE, outline=INK, width=3)
    for cx in [150, 500]:
        d.rectangle((cx - 18, 650, cx + 18, 900), fill=STONE, outline=INK, width=3)
        polygon(d, [(cx - 20, 650), (cx + 20, 650), (cx, 540)], fill=STONE, outline=INK, width=3)
    d.rectangle((150, 910, 510, 950), fill=(235, 232, 215, 255), outline=INK, width=3)
    # Side.
    d.rectangle((805, 520, 960, 900), fill=STONE, outline=INK, width=4)
    polygon(d, [(780, 520), (883, 405), (985, 520)], fill=ROOF, outline=INK, width=4)
    for cx in [820, 940]:
        d.rectangle((cx - 20, 390, cx + 20, 520), fill=STONE, outline=INK, width=3)
        polygon(d, [(cx - 20, 390), (cx + 20, 390), (cx, 300)], fill=STONE, outline=INK, width=3)
    d.rectangle((760, 900, 1000, 950), fill=(235, 232, 215, 255), outline=INK, width=3)
    dashed(d, (880, 330), (880, 950), width=2)
    # Top.
    d.rectangle((1370, 455, 1620, 850), fill=STONE, outline=INK, width=4)
    d.rectangle((1320, 530, 1670, 850), fill=(235, 232, 215, 255), outline=INK, width=3)
    for x in [1360, 1450, 1540, 1630]:
        d.rectangle((x - 24, 425, x + 24, 505), fill=STONE, outline=INK, width=3)
    dashed(d, (1495, 455), (1495, 850), width=2)
    d.text((1305, 920), "tower footprints + nave box + front porch", font=FONT_SMALL, fill=MUTED)
    out = output_dir / "sagrada_three_view_planning_sketch.png"
    img.convert("RGB").save(out, quality=95)
    return out


def make_sketch_pack(image_path: Path, output_dir: Path) -> dict[str, Any]:
    source = Image.open(image_path).convert("RGB")
    source_thumb = ImageOps.contain(source, (560, 700), Image.Resampling.LANCZOS)
    source_thumb.save(output_dir / "source_image_thumb.png")
    W, H, scale = 1700, 2100, 2

    structural = Image.new("RGBA", (W, H), PAPER)
    d = ImageDraw.Draw(structural)
    d.text((80, 58), "Sagrada-style Cathedral - Structural Sketch", font=FONT_H1, fill=INK)
    d.text((80, 112), "Abstracted as nave shells + four tower shafts + spire caps + facade appliques.", font=FONT_BODY, fill=MUTED)
    parts = draw_cathedral_shape(d, numbered=False)
    draw_sketch_legend(d, 70, 1915)
    structural_path = output_dir / "sagrada_structural_sketch.png"
    structural.resize((W * scale, H * scale), Image.Resampling.LANCZOS).convert("RGB").save(structural_path, quality=95)

    numbered = Image.new("RGBA", (W, H), PAPER)
    d = ImageDraw.Draw(numbered)
    d.text((80, 58), "Sagrada-style Cathedral - Numbered Semantic Parts", font=FONT_H1, fill=INK)
    d.text((80, 112), "Semantic part map used before CAD-style panel layout and RAG-guided paper engineering.", font=FONT_BODY, fill=MUTED)
    draw_cathedral_shape(d, numbered=True)
    numbered_path = output_dir / "sagrada_numbered_parts_sketch.png"
    numbered.resize((W * scale, H * scale), Image.Resampling.LANCZOS).convert("RGB").save(numbered_path, quality=95)

    three = make_three_view(output_dir)
    contact = Image.new("RGB", (2300, 1450), (246, 248, 251))
    cd = ImageDraw.Draw(contact)
    cd.text((60, 45), "Sagrada-style cathedral abstraction sheet", font=FONT_H1, fill=INK)
    items = [
        ("source", output_dir / "source_image_thumb.png"),
        ("structural sketch", structural_path),
        ("numbered parts", numbered_path),
        ("three-view plan", three),
    ]
    positions = [(70, 150), (570, 150), (1120, 150), (1670, 150)]
    for (name, path), pos in zip(items, positions):
        im = Image.open(path).convert("RGB")
        thumb = ImageOps.contain(im, (480, 1030), Image.Resampling.LANCZOS)
        contact.paste(thumb, pos)
        cd.text((pos[0], pos[1] + thumb.height + 25), name, font=FONT_BODY, fill=INK)
    contact_path = output_dir / "sagrada_sketch_contact_sheet.png"
    contact.save(contact_path, quality=95)

    manifest = {
        "input_image": str(image_path),
        "part_count": len(parts),
        "parts": [
            {"id": i + 1, "name": name, "poly": payload["poly"]}
            for i, (name, payload) in enumerate(parts.items())
        ],
        "outputs": [str(structural_path), str(numbered_path), str(three), str(contact_path)],
        "design_note": "Multi-spire cathedral should be built as nave/wing shells plus separate tower shafts, spire caps, buttresses and facade appliques.",
    }
    (output_dir / "sketch_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def build_query_packet(manifest: dict[str, Any], output_dir: Path) -> Path:
    query = {
        "object_type": "multi_spire_cathedral",
        "image_part_segmentation": {
            "source": "structural_sketch",
            "parts": manifest["parts"],
            "semantic_groups": {
                "structure": ["central nave shell", "side nave shells", "four tower shafts", "front gable roof"],
                "local_depth": ["deep entrance arch", "buttress legs", "side pinnacles"],
                "applique": ["tower window strips", "rose/oval window", "sculpture panels", "stone facade panels"],
            },
        },
        "mesh_analysis": {
            "source": "sketch_structural_proxy_before_mesh",
            "quality": "clean_abstracted_massing",
            "mass_graph": [
                {"id": "central_nave", "type": "long_hall flat_modern_block gable_front_wall", "height_ratio": 0.45},
                {"id": "four_main_towers", "type": "spire tower_vertical rectangular_tower_shell multi_facet_spire", "count": 4},
                {"id": "side_pinnacles", "type": "spire four_facet_spire local_component", "count": 4},
                {"id": "front_gable", "type": "gable_roof_prism roof_ridge_connector", "slope": "steep"},
                {"id": "facade_details", "type": "dense_facade_applique window_applique_grid facade_texture_panel door_applique", "density": "very_high"},
                {"id": "internal_support", "type": "internal_roof_rib display_base alignment_slot"},
            ],
            "failure_modes": ["construction_cranes_ignored", "thin_spires_need_simplified_faceted_shells"],
        },
        "style_features": {
            "archetype": "religious_building",
            "roof_type": ["spire", "gable_roof", "roof_cap_with_tabs"],
            "facade_detail_density": "high",
            "needs_internal_support": True,
            "preferred_templates": [
                "four_facet_spire",
                "multi_facet_spire",
                "rectangular_tower_shell",
                "stacked_tower_segments",
                "gable_front_wall",
                "gable_roof_prism",
                "roof_cap_with_tabs",
                "internal_roof_rib",
                "door_applique",
                "facade_texture_panel",
                "window_applique_grid",
                "repeated_window_appliques",
                "display_base",
                "alignment_slot",
            ],
        },
    }
    out = output_dir / "rag_query_from_sagrada_sketch.json"
    out.write_text(json.dumps(query, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def run_rag(query_path: Path, kb_dir: Path, output_dir: Path) -> dict[str, Any]:
    raw = output_dir / "rag_result_raw.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "query_papercraft_rag_kb.py"),
            "--query",
            str(query_path),
            "--kb-dir",
            str(kb_dir),
            "--top-k",
            "60",
            "--output",
            str(raw),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    result = json.loads(raw.read_text(encoding="utf-8"))
    result["retrieved_cases"] = rerank_cathedral_cases(result.get("retrieved_cases", []))
    result["rerank_note"] = "Cathedral rerank: prioritize Sagrada Familia, multi-spire cathedrals, spire/tower shells, dense facade appliques and official marker density."
    reranked = output_dir / "rag_result_reranked.json"
    reranked.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def rerank_cathedral_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for case in cases:
        title = str(case.get("title", "")).lower()
        classification = str(case.get("classification", ""))
        tags = set(case.get("structure_tags", []) or [])
        templates = set(case.get("template_candidates", []) or [])
        score = float(case.get("score", 0.0))
        bonus = 0.0
        if "sagrada familia" in title:
            bonus += 1.45
        if "cathedral" in title or "church" in title or classification == "religious_building":
            bonus += 0.55
        if "spire" in tags:
            bonus += 0.32
        if "dense_facade_applique" in tags:
            bonus += 0.22
        if {"four_facet_spire", "multi_facet_spire"} & templates:
            bonus += 0.28
        if {"gable_front_wall", "gable_roof_prism"} & templates:
            bonus += 0.18
        if {"window_applique_grid", "facade_texture_panel", "door_applique"} & templates:
            bonus += 0.18
        if {"internal_roof_rib", "roof_cap_with_tabs"} & templates:
            bonus += 0.12
        if classification == "scene_diorama":
            bonus -= 0.18
        case = dict(case)
        case["base_score"] = case.get("score", 0.0)
        case["rerank_bonus"] = round(bonus, 4)
        case["score"] = round(score + bonus, 4)
        output.append(case)
    return sorted(output, key=lambda row: row["score"], reverse=True)


def design_spec(rag: dict[str, Any]) -> dict[str, Any]:
    refs = rag.get("retrieved_cases", [])[:6]
    return {
        "version": "sagrada_cathedral_sketch_rag_v1",
        "principle": "Build the cathedral as shells and tower subassemblies; dense ornament becomes numbered appliques, not raw mesh fragments.",
        "rag_references": [
            {
                "contents_id": c.get("contents_id"),
                "title": c.get("title"),
                "classification": c.get("classification"),
                "score": c.get("score"),
                "reuse": c.get("reuse_suggestion", []),
                "learned_patterns": (c.get("official_part_graph_candidate_summary") or {}).get("learned_patterns", []),
            }
            for c in refs
        ],
        "parts": [
            {"code": "A1", "name": "central facade shell", "layer": "L1_main_structure"},
            {"code": "A2", "name": "left side nave shell", "layer": "L1_main_structure"},
            {"code": "A3", "name": "right side nave shell", "layer": "L1_main_structure"},
            {"code": "R1", "name": "front triangular gable roof", "layer": "L1_main_structure"},
            {"code": "T1-T4", "name": "four main tower shafts", "layer": "L1_main_structure"},
            {"code": "P1-P4", "name": "four tall spire caps", "layer": "L1_main_structure"},
            {"code": "B1", "name": "deep entrance arch", "layer": "L3_local_components"},
            {"code": "B2", "name": "branching buttress legs", "layer": "L3_local_components"},
            {"code": "B3", "name": "side pinnacle set", "layer": "L3_local_components"},
            {"code": "C1", "name": "oval rose window applique", "layer": "L4_visual_appliques"},
            {"code": "C2", "name": "tower vertical window strips", "layer": "L4_visual_appliques"},
            {"code": "C3", "name": "facade sculpture panels", "layer": "L4_visual_appliques"},
            {"code": "C4", "name": "stone texture facade panels", "layer": "L4_visual_appliques"},
            {"code": "S1", "name": "display base with tower footprints", "layer": "L2_connection_system"},
            {"code": "S2", "name": "tower internal ribs", "layer": "L2_connection_system"},
            {"code": "S3", "name": "nave roof brace and alignment slots", "layer": "L2_connection_system"},
        ],
        "assembly_order": [
            "Score all dashed fold lines before cutting.",
            "Build A1 central facade shell and glue it to S1 base footprint.",
            "Build A2/A3 side nave shells and attach them behind A1.",
            "Build four T tower shafts; insert S2 ribs before closing the tower tubes.",
            "Fold and glue P spire caps, then attach them to the tower shafts.",
            "Attach R1 gable roof and B1 entrance arch; add B2 buttress legs after the facade is square.",
            "Attach C1/C2/C3/C4 applique details after the main structure is stable.",
            "Use S3 brace to lock roof/tower spacing; compare front and side planning views before final glue sets.",
        ],
        "official_style_rules_applied": [
            "Sagrada Familia official case is prioritized for multi-spire decomposition and dense tabs.",
            "ChristChurch/Cologne/Milan cases supply dense facade applique and marker patterns.",
            "Towers are rebuilt as clean tower shells with separate spire caps.",
            "Cranes are ignored as background, not paper parts.",
            "All ornament is separate applique or shallow component to avoid noisy mesh fragments.",
        ],
    }


def draw_box_net(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, dpt: int, code: str, name: str, glue: GlueNumbers, *, detail: str = "") -> None:
    front = (x + dpt, y + dpt, x + dpt + w, y + dpt + h)
    left = (x, y + dpt, x + dpt, y + dpt + h)
    right = (x + dpt + w, y + dpt, x + dpt + w + dpt, y + dpt + h)
    back = (x + dpt + w + dpt, y + dpt, x + dpt + w + dpt + w, y + dpt + h)
    top = (x + dpt, y, x + dpt + w, y + dpt)
    bottom = (x + dpt, y + dpt + h, x + dpt + w, y + dpt + h + dpt)
    for r in [left, front, right, back, top, bottom]:
        rect(draw, r, STONE, CUT, 4)
        draw_stone_texture(draw, r, step=34)
    for p0, p1 in [
        ((front[0], front[1]), (front[0], front[3])),
        ((front[2], front[1]), (front[2], front[3])),
        ((front[0], front[1]), (front[2], front[1])),
        ((front[0], front[3]), (front[2], front[3])),
    ]:
        dashed(draw, p0, p1, width=3)
    for edge, r in [("left", left), ("right", back), ("top", top), ("bottom", bottom)]:
        add_tab(draw, edge, r, glue, length=44)
    part_label(draw, front[0] + 12, front[1] + 12, code, name, RED)
    if detail == "facade":
        polygon(draw, [(front[0] + 60, front[3]), (front[0] + w // 2, front[1] + 180), (front[2] - 60, front[3])], fill=(118, 111, 102, 255), outline=INK, width=4)
        draw.ellipse((front[0] + w // 2 - 50, front[1] + 210, front[0] + w // 2 + 50, front[1] + 310), fill=(135, 180, 190, 255), outline=INK, width=3)


def draw_tower_net(draw: ImageDraw.ImageDraw, x: int, y: int, code: str, name: str, glue: GlueNumbers) -> None:
    draw_box_net(draw, x, y, 150, 620, 70, code, name, glue)
    draw_window_strip(draw, (x + 90, y + 170, x + 200, y + 610), count=3, fill=(38, 42, 39, 255))


def draw_spire_net(draw: ImageDraw.ImageDraw, x: int, y: int, code: str, name: str, glue: GlueNumbers, *, tall=True) -> None:
    h = 360 if tall else 240
    w = 150 if tall else 105
    panels = []
    for i in range(4):
        px = x + i * (w + 8)
        tri = [(px, y + h), (px + w, y + h), (px + w // 2, y)]
        polygon(draw, tri, fill=(226, 209, 154, 255), outline=CUT, width=4)
        dashed(draw, tri[0], tri[2], width=2)
        panels.append((px, y, px + w, y + h))
    add_tab(draw, "left", (x, y, x + w, y + h), glue, length=38)
    add_tab(draw, "right", (x + 3 * (w + 8), y, x + 4 * w + 3 * 8, y + h), glue, length=38)
    part_label(draw, x + 10, y + h + 18, code, name, BLUE)


def draw_flat_applique(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int], code: str, name: str, glue: GlueNumbers, *, kind: str) -> None:
    if kind == "window":
        draw_window_strip(draw, r, count=6, fill=(40, 45, 42, 255))
    elif kind == "rose":
        rect(draw, r, (230, 236, 232, 255), BLUE, 4)
        cx, cy = (r[0] + r[2]) // 2, (r[1] + r[3]) // 2
        draw.ellipse((cx - 55, cy - 55, cx + 55, cy + 55), fill=(135, 180, 190, 255), outline=INK, width=3)
        for a in range(0, 360, 30):
            ex = cx + int(math.cos(math.radians(a)) * 55)
            ey = cy + int(math.sin(math.radians(a)) * 55)
            draw.line((cx, cy, ex, ey), fill=BLUE, width=2)
    elif kind == "sculpture":
        rect(draw, r, (214, 207, 190, 255), STONE_DARK, 4)
        for x in range(r[0] + 25, r[2] - 30, 85):
            draw.arc((x, r[1] + 18, x + 70, r[1] + 130), 180, 360, fill=INK, width=3)
            draw.rectangle((x + 8, r[1] + 75, x + 62, r[3] - 18), outline=STONE_DARK, width=2)
    else:
        rect(draw, r, STONE, STONE_DARK, 4)
        draw_stone_texture(draw, r, step=24)
    add_tab(draw, "left", r, glue, length=34)
    add_tab(draw, "right", r, glue, length=34)
    part_label(draw, r[0] + 10, r[1] + 10, code, name, BLUE)


def make_proxy_preview(output_dir: Path) -> Path:
    img = Image.new("RGBA", (1500, 1250), (246, 248, 251, 255))
    d = ImageDraw.Draw(img)
    d.text((55, 35), "Assembled proxy - multi-spire cathedral", font=FONT_H1, fill=INK)
    rect(d, (520, 655, 980, 1080), STONE, CUT, 5)
    polygon(d, [(480, 655), (750, 475), (1020, 655)], fill=ROOF, outline=CUT, width=5)
    rect(d, (400, 780, 530, 1080), STONE, CUT, 4)
    rect(d, (970, 780, 1100, 1080), STONE, CUT, 4)
    for cx, by, h, w in [(520, 655, 520, 95), (670, 610, 610, 100), (830, 610, 610, 100), (980, 655, 520, 95)]:
        draw_spire(d, cx, by, h, w)
    polygon(d, [(300, 1080), (1200, 1080), (1280, 1160), (220, 1160)], fill=(235, 232, 215, 255), outline=CUT, width=5)
    d.text((60, 1185), "Proxy: nave shell + side wings + four tower shafts + separate spire caps and facade appliques.", font=FONT_BODY, fill=MUTED)
    out = output_dir / "sagrada_assembled_proxy_preview.png"
    img.convert("RGB").save(out, quality=95)
    return out


def make_print_pages(spec: dict[str, Any], output_dir: Path) -> list[Path]:
    glue = GlueNumbers()
    pages: list[Image.Image] = []

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 1 - Nave and Side Shells", 1, "Build big volume shells before adding towers and ornament.")
    draw_box_net(d, 130, 360, 620, 510, 170, "A1", "central facade shell", glue, detail="facade")
    draw_box_net(d, 130, 1360, 360, 360, 120, "A2", "left side nave", glue)
    draw_box_net(d, 900, 1360, 360, 360, 120, "A3", "right side nave", glue)
    polygon(d, [(1550, 520), (1980, 520), (1765, 300)], fill=ROOF, outline=CUT, width=4)
    rect(d, (1570, 520, 1960, 670), ROOF, CUT, 4)
    add_tab(d, "bottom", (1570, 520, 1960, 670), glue, length=42)
    part_label(d, 1580, 535, "R1", "front triangular gable roof", RED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 2 - Tower Shafts and Spire Caps", 2, "Official-style tower subassemblies: shaft first, rib inside, cap last.")
    positions = [(130, 320), (650, 320), (1170, 320), (1690, 320)]
    for i, pos in enumerate(positions, start=1):
        draw_tower_net(d, pos[0], pos[1], f"T{i}", f"tower shaft {i}", glue)
    y = 1390
    for i in range(4):
        draw_spire_net(d, 130 + (i % 2) * 1040, y + (i // 2) * 520, f"P{i+1}", f"spire cap {i+1}", glue)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 3 - Facade Appliques and Local Components", 3, "Dense ornament is printed as separate numbered panels, not raw mesh fragments.")
    draw_flat_applique(d, (150, 330, 920, 500), "C2", "tower window strip set", glue, kind="window")
    draw_flat_applique(d, (150, 620, 520, 850), "C1", "oval rose window", glue, kind="rose")
    draw_flat_applique(d, (650, 620, 1540, 850), "C3", "facade sculpture panels", glue, kind="sculpture")
    draw_flat_applique(d, (150, 1000, 1320, 1160), "C4", "stone texture panels", glue, kind="stone")
    for i, x in enumerate([150, 430, 710, 990, 1270], start=1):
        polygon(d, [(x, 1550), (x + 90, 1280), (x + 180, 1550)], fill=(220, 215, 200, 255), outline=CUT, width=4)
        part_label(d, x + 5, 1565, f"B2-{i}", "buttress leg", BLUE)
    for i, x in enumerate([1600, 1725, 1850, 1975], start=1):
        draw_spire_net(d, x, 1280, f"B3-{i}", "side pinnacle", glue, tall=False)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 4 - Base, Ribs and Alignment", 4, "These support parts keep the four towers upright and spaced.")
    base = (240, 350, 1840, 1780)
    rect(d, base, (235, 232, 215, 255), CUT, 5)
    d.text((280, 390), "S1 display base with tower footprints", font=FONT_H2, fill=INK)
    for i, (x, y, w, h) in enumerate([(670, 660, 110, 210), (845, 590, 120, 260), (1030, 590, 120, 260), (1210, 660, 110, 210), (650, 1000, 690, 500)], start=1):
        d.rectangle((x, y, x + w, y + h), outline=[RED, BLUE, GREEN, STONE_DARK, BRICK][(i - 1) % 5], width=4)
        d.text((x + 8, y + 10), f"slot {i}", font=FONT_SMALL, fill=INK)
    for i, y in enumerate([1960, 2150, 2340], start=1):
        rect(d, (250, y, 1250, y + 115), (245, 248, 250, 255), STONE_DARK, 3)
        dashed(d, (350, y + 58), (1140, y + 58), width=2)
        part_label(d, 265, y + 12, f"S2-{i}", "tower internal rib", RED)
    rect(d, (1450, 1980, 2180, 2160), (245, 248, 250, 255), STONE_DARK, 3)
    dashed(d, (1530, 2070), (2100, 2070), width=2)
    part_label(d, 1465, 1995, "S3", "nave roof brace", RED)
    pages.append(p)

    paths = []
    for idx, page in enumerate(pages, start=1):
        path = output_dir / f"print_sheet_{idx:02d}.png"
        page.convert("RGB").save(path, quality=95)
        paths.append(path)
    make_pdf(paths, output_dir / "printable_net_sagrada_rag.pdf")
    return paths


def make_instruction_pages(spec: dict[str, Any], output_dir: Path) -> list[Path]:
    structural = Image.open(output_dir / "sagrada_structural_sketch.png").convert("RGB")
    numbered = Image.open(output_dir / "sagrada_numbered_parts_sketch.png").convert("RGB")
    three = Image.open(output_dir / "sagrada_three_view_planning_sketch.png").convert("RGB")
    proxy = Image.open(output_dir / "sagrada_assembled_proxy_preview.png").convert("RGB")
    pages = []
    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 1 - Design Basis", 5, "Latest scheme: structural sketch + RAG + layered official-style parts.")
    paste_fit(p, structural, (130, 250, 1030, 1750))
    paste_fit(p, proxy, (1190, 310, 2280, 1320))
    d.text((1190, 1390), "Layer logic", font=FONT_H2, fill=INK)
    for i, text in enumerate(spec["official_style_rules_applied"]):
        d.text((1190, 1450 + i * 45), f"- {text}", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 2 - RAG References Used", 6, "RAG reranked toward Sagrada Familia and multi-spire cathedral PDFs.")
    y = 250
    for i, ref in enumerate(spec["rag_references"][:6], start=1):
        box = (150, y, 2320, y + 290)
        d.rounded_rectangle(box, radius=18, outline=(215, 223, 235, 255), width=3, fill=(250, 252, 255, 255))
        marker(d, box[0] + 35, box[1] + 42, str(i))
        d.text((box[0] + 80, box[1] + 25), f"{ref['contents_id']} - {ref['title']}", font=FONT_H2, fill=INK)
        d.text((box[0] + 80, box[1] + 75), f"{ref['classification']} / reranked score: {ref['score']}", font=FONT_BODY, fill=MUTED)
        d.text((box[0] + 80, box[1] + 118), "Reuse: " + ", ".join(ref.get("reuse", [])[:7]), font=FONT_BODY, fill=INK)
        patterns = ", ".join(ref.get("learned_patterns", [])[:4]) or "case-level structure/instruction style"
        d.text((box[0] + 80, box[1] + 160), "Patterns: " + patterns, font=FONT_BODY, fill=MUTED)
        y += 330
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 3 - Assembly Sequence", 7, "Build volume and tower spacing first; ornament goes on last.")
    y = 270
    for i, step in enumerate(spec["assembly_order"], start=1):
        marker(d, 170, y + 22, str(i))
        d.text((220, y), step, font=FONT_BODY, fill=INK)
        y += 95
    paste_fit(p, numbered, (220, 1060, 1110, 2500))
    paste_fit(p, three, (1250, 1110, 2290, 1850))
    d.text((1250, 1940), "Critical checks before final glue", font=FONT_H2, fill=INK)
    checks = [
        "Four main tower shafts stand vertical and symmetric.",
        "Spire caps are attached after tower ribs are inside.",
        "Entrance arch sits in front of A1, not printed flat onto the shell.",
        "Cranes/background are ignored; only cathedral parts are used.",
    ]
    for i, text in enumerate(checks):
        d.text((1250, 2000 + i * 45), f"- {text}", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 4 - Part Inventory", 8, "Parts are grouped by official papercraft layers.")
    groups: dict[str, list[dict[str, Any]]] = {}
    for part in spec["parts"]:
        groups.setdefault(part["layer"], []).append(part)
    y = 250
    for layer, parts in groups.items():
        d.text((150, y), layer, font=FONT_H2, fill=RED)
        y += 50
        for part in parts:
            d.text((175, y), f"{part['code']}  {part['name']}", font=FONT_BODY, fill=INK)
            y += 40
        y += 28
    d.text((150, 2850), "Caveat", font=FONT_H2, fill=INK)
    d.text((150, 2910), "This is a software-side official-style pack. The multi-spire model still needs physical print-cut-glue validation.", font=FONT_BODY, fill=MUTED)
    pages.append(p)
    paths = []
    for idx, page in enumerate(pages, start=1):
        path = output_dir / f"instruction_page_{idx:02d}.png"
        page.convert("RGB").save(path, quality=95)
        paths.append(path)
    make_pdf(paths, output_dir / "assembly_instructions_sagrada_rag.pdf")
    return paths


def make_contact_sheet(output_dir: Path) -> Path:
    sheet = Image.new("RGB", (2400, 1600), (246, 248, 251))
    d = ImageDraw.Draw(sheet)
    d.text((60, 40), "Sagrada-style cathedral sketch-RAG papercraft pack", font=FONT_H1, fill=INK)
    items = [
        ("source", output_dir / "source_image_thumb.png"),
        ("structural sketch", output_dir / "sagrada_structural_sketch.png"),
        ("assembled proxy", output_dir / "sagrada_assembled_proxy_preview.png"),
        ("print sheet 1", output_dir / "print_sheet_01.png"),
        ("print sheet 2", output_dir / "print_sheet_02.png"),
        ("instructions", output_dir / "instruction_page_03.png"),
    ]
    positions = [(70, 145), (840, 145), (1610, 145), (70, 855), (840, 855), (1610, 855)]
    for (name, path), pos in zip(items, positions):
        im = Image.open(path).convert("RGB")
        thumb = ImageOps.contain(im, (690, 610), Image.Resampling.LANCZOS)
        sheet.paste(thumb, pos)
        d.text((pos[0], pos[1] + 625), name, font=FONT_BODY, fill=INK)
    out = output_dir / "sagrada_rag_overview_contact_sheet.png"
    sheet.save(out, quality=95)
    return out


def export_glb(output_dir: Path) -> Path | None:
    try:
        import trimesh
    except Exception:
        return None
    scene = trimesh.Scene()

    def add_box(name: str, ext: tuple[float, float, float], loc: tuple[float, float, float], color=(225, 218, 198, 255)) -> None:
        mesh = trimesh.creation.box(extents=ext)
        mesh.apply_translation(loc)
        mesh.visual.vertex_colors = color
        scene.add_geometry(mesh, node_name=name)

    add_box("central_facade", (2.4, 1.0, 2.0), (0, 0, 1.1))
    add_box("left_wing", (0.9, 1.2, 1.45), (-1.55, 0.15, 0.85))
    add_box("right_wing", (0.9, 1.2, 1.45), (1.55, 0.15, 0.85))
    for i, x in enumerate([-1.05, -0.35, 0.35, 1.05], start=1):
        add_box(f"tower_{i}", (0.36, 0.42, 3.2), (x, -0.08, 2.65))
        cone = trimesh.creation.cone(radius=0.24, height=1.05, sections=5)
        cone.apply_translation((x, -0.08, 4.75))
        cone.visual.vertex_colors = (226, 209, 154, 255)
        scene.add_geometry(cone, node_name=f"spire_{i}")
    add_box("base", (4.0, 2.0, 0.12), (0, 0, 0.05), color=(235, 232, 215, 255))
    out = output_dir / "sagrada_proxy.glb"
    scene.export(out)
    return out


def write_report(output_dir: Path, spec: dict[str, Any], glb: Path | None) -> None:
    lines = [
        "# Sagrada-style cathedral sketch-RAG papercraft report",
        "",
        "## Method",
        "",
        "- Input image is converted into a multi-spire cathedral structural sketch.",
        "- RAG is reranked toward Sagrada Familia and cathedral PDF examples.",
        "- Paper design uses nave shells, tower shafts, spire caps, buttresses and applique sheets.",
        "",
        "## Top references",
        "",
    ]
    for ref in spec["rag_references"][:6]:
        lines.append(f"- {ref['contents_id']} - {ref['title']} ({ref['classification']}, score {ref['score']})")
    lines += [
        "",
        "## Outputs",
        "",
        "- printable_net_sagrada_rag.pdf",
        "- assembly_instructions_sagrada_rag.pdf",
        "- sagrada_proxy.glb" if glb else "- GLB export unavailable",
        "- rendered_pdf_qa_contact_sheet.png",
        "",
        "## Risk",
        "",
        "- The real cathedral is extremely ornate; this pack uses simplified tower/spire shells.",
        "- Background construction cranes are intentionally ignored.",
        "- Physical build validation is required.",
    ]
    (output_dir / "sagrada_rag_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    ensure_dir(args.output_dir)
    manifest = make_sketch_pack(args.image, args.output_dir)
    query = build_query_packet(manifest, args.output_dir)
    rag = run_rag(query, args.kb_dir, args.output_dir)
    spec = design_spec(rag)
    (args.output_dir / "design_spec_sagrada_rag.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    make_proxy_preview(args.output_dir)
    print_pages = make_print_pages(spec, args.output_dir)
    instruction_pages = make_instruction_pages(spec, args.output_dir)
    overview = make_contact_sheet(args.output_dir)
    rendered = []
    rendered += render_pdf(args.output_dir / "printable_net_sagrada_rag.pdf", args.output_dir / "rendered_pdf_checks", max_pages=4)
    rendered += render_pdf(args.output_dir / "assembly_instructions_sagrada_rag.pdf", args.output_dir / "rendered_pdf_checks", max_pages=4)
    qa = make_pdf_qa_contact(rendered, args.output_dir) if rendered else None
    glb = export_glb(args.output_dir)
    write_report(args.output_dir, spec, glb)
    summary = {
        "status": "sagrada_cathedral_sketch_rag_papercraft_generated_needs_physical_validation",
        "output_dir": str(args.output_dir.resolve()),
        "print_pages": [str(p) for p in print_pages],
        "instruction_pages": [str(p) for p in instruction_pages],
        "overview_contact_sheet": str(overview),
        "pdf_qa_contact_sheet": str(qa) if qa else None,
        "glb": str(glb) if glb else None,
        "top_rag_reference": spec["rag_references"][0] if spec["rag_references"] else None,
        "part_count": len(spec["parts"]),
    }
    (args.output_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
