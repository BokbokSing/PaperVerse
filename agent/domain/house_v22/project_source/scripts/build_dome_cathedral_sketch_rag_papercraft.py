#!/usr/bin/env python3
"""Sketch + RAG papercraft generator for a dome cathedral / basilica."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_sketch_rag_papercraft import (  # noqa: E402
    BLUE,
    BRICK,
    CUT,
    FOLD,
    INK,
    MUTED,
    PAGE,
    PAPER,
    RED,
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


DEFAULT_IMAGE = Path("/var/folders/wz/ss9_lqfs4dq4dx4z8k6f7d9w0000gn/T/codex-clipboard-8dd5d5fc-0541-4961-8350-994f83ecd318.png")
DEFAULT_KB = ROOT / "outputs" / "papercraft_rag_kb_v1"
DEFAULT_OUTPUT = ROOT / "outputs" / "dome_cathedral_sketch_rag_papercraft_v1"

FONT_H1 = font(46, True)
FONT_H2 = font(30, True)
FONT_BODY = font(22)
FONT_SMALL = font(17)
FONT_TINY = font(14)

STONE = (232, 226, 209, 255)
STONE_DARK = (139, 131, 114, 255)
DOME = (202, 211, 205, 255)
DOME_RIB = (130, 136, 130, 255)
SHADOW = (82, 85, 82, 255)
GOLD = (184, 139, 62, 255)
ROOF = (177, 189, 186, 255)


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
        draw.line((x0 + 6, y, x1 - 6, y), fill=(176, 168, 148, 120), width=2)
    for x in range(x0 + step, x1, step):
        draw.line((x, y0 + 6, x, y1 - 6), fill=(255, 255, 255, 80), width=1)


def draw_column_row(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int], count: int = 14) -> None:
    x0, y0, x1, y1 = r
    rect(draw, r, STONE, STONE_DARK, 4)
    draw_stone_texture(draw, r, step=44)
    gap = (x1 - x0) / count
    for i in range(count):
        cx = int(x0 + gap * (i + 0.5))
        draw.rectangle((cx - 8, y0 + 18, cx + 8, y1 - 25), fill=(238, 233, 217, 255), outline=STONE_DARK, width=2)
        draw.ellipse((cx - 13, y0 + 8, cx + 13, y0 + 30), fill=STONE, outline=STONE_DARK, width=2)
        draw.rectangle((cx - 16, y1 - 28, cx + 16, y1 - 18), fill=STONE_DARK)


def dome_arc_points(cx: int, cy: int, rx: int, ry: int, steps: int = 48) -> list[tuple[int, int]]:
    pts = []
    for i in range(steps + 1):
        a = math.pi - (math.pi * i / steps)
        pts.append((int(cx + math.cos(a) * rx), int(cy - math.sin(a) * ry)))
    return pts


def draw_dome(draw: ImageDraw.ImageDraw, cx: int, base_y: int, rx: int, ry: int) -> list[tuple[int, int]]:
    arc = dome_arc_points(cx, base_y, rx, ry)
    poly = [(cx - rx, base_y)] + arc + [(cx + rx, base_y)]
    polygon(draw, poly, fill=DOME, outline=INK, width=5)
    # Meridians approximate segmented dome petals.
    for t in [i / 12 for i in range(1, 12)]:
        a = math.pi - math.pi * t
        x = int(cx + math.cos(a) * rx)
        y = int(base_y - math.sin(a) * ry)
        draw.line((cx, base_y, x, y), fill=DOME_RIB, width=3)
    for t in [0.28, 0.48, 0.67]:
        y = int(base_y - ry * t)
        span = int(rx * math.sqrt(max(0.0, 1 - t * t)))
        dashed(draw, (cx - span, y), (cx + span, y), fill=(255, 255, 255, 150), width=2, dash=22, gap=14)
    return poly


def draw_lantern(draw: ImageDraw.ImageDraw, cx: int, base_y: int) -> list[tuple[int, int]]:
    drum = (cx - 85, base_y - 230, cx + 85, base_y)
    rect(draw, drum, STONE, STONE_DARK, 4)
    draw_column_row(draw, (cx - 76, base_y - 205, cx + 76, base_y - 42), count=5)
    polygon(draw, [(cx - 65, base_y - 230), (cx + 65, base_y - 230), (cx + 42, base_y - 300), (cx - 42, base_y - 300)], fill=STONE, outline=INK, width=4)
    polygon(draw, [(cx - 35, base_y - 300), (cx + 35, base_y - 300), (cx, base_y - 410)], fill=(226, 209, 154, 255), outline=INK, width=4)
    draw.ellipse((cx - 16, base_y - 430, cx + 16, base_y - 398), fill=GOLD, outline=INK, width=3)
    return [(cx - 85, base_y), (cx + 85, base_y), (cx + 65, base_y - 230), (cx, base_y - 430), (cx - 65, base_y - 230)]


def draw_dome_cathedral_shape(draw: ImageDraw.ImageDraw, *, numbered: bool = False) -> dict[str, Any]:
    parts: dict[str, Any] = {}
    base = [(255, 1745), (1460, 1745), (1540, 1865), (175, 1865)]
    lower_roof = [(330, 1515), (610, 1360), (850, 1515), (1115, 1370), (1375, 1515), (1410, 1745), (295, 1745)]
    drum = (475, 1070, 1235, 1340)
    upper_band = (520, 1010, 1190, 1088)
    dome_poly = draw_dome(draw, 855, 1010, 365, 330)
    lantern_poly = draw_lantern(draw, 855, 690)
    polygon(draw, base, fill=(235, 232, 215, 255), outline=INK, width=5)
    polygon(draw, lower_roof, fill=ROOF, outline=INK, width=5)
    draw_column_row(draw, drum, count=16)
    rect(draw, upper_band, (222, 216, 196, 255), STONE_DARK, 4)
    for x in range(550, 1180, 60):
        draw.rectangle((x, 1032, x + 24, 1068), fill=SHADOW, outline=STONE_DARK, width=2)
    parts["A1 lower roof/base shell"] = {"poly": lower_roof}
    parts["A2 column drum shell"] = {"poly": [(drum[0], drum[1]), (drum[2], drum[1]), (drum[2], drum[3]), (drum[0], drum[3])]}
    parts["A3 segmented dome shell"] = {"poly": dome_poly}
    parts["A4 lantern tower shell"] = {"poly": lantern_poly}
    parts["P1 gold spire cap"] = {"poly": [(820, 390), (890, 390), (855, 260)]}
    parts["C1 column arcade applique"] = {"poly": [(drum[0], drum[1]), (drum[2], drum[1]), (drum[2], drum[3]), (drum[0], drum[3])]}
    parts["C2 dome rib applique strips"] = {"poly": dome_poly}
    parts["C3 upper window band applique"] = {"poly": [(upper_band[0], upper_band[1]), (upper_band[2], upper_band[1]), (upper_band[2], upper_band[3]), (upper_band[0], upper_band[3])]}
    parts["S1 display base / footprint"] = {"poly": base}
    parts["S2 dome internal ribs"] = {"poly": [(490, 1010), (855, 680), (1220, 1010), (855, 1010)]}
    parts["S3 drum alignment ring"] = {"poly": [(500, 1330), (1210, 1330), (1210, 1390), (500, 1390)]}
    # Foreground side roof blocks are simplified, not full city skyline.
    for pts in [[(280, 1745), (395, 1560), (510, 1745)], [(1200, 1745), (1320, 1580), (1440, 1745)]]:
        polygon(draw, pts, fill=(151, 116, 74, 255), outline=INK, width=4)
    for y in [1010, 1088, 1340, 1515, 1745]:
        dashed(draw, (245, y), (1470, y), fill=(112, 125, 137, 170), width=3)
    if numbered:
        for i, (name, payload) in enumerate(parts.items(), start=1):
            poly = payload["poly"]
            x = int(sum(p[0] for p in poly) / len(poly))
            y = int(sum(p[1] for p in poly) / len(poly))
            label(draw, x - 95, y - 18, f"{i:02d} {name}", RED if name[0] in "APS" else BLUE)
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
    draw.rectangle((x, y - 22, x + 100, y + 22), fill=DOME, outline=DOME_RIB, width=3)
    draw.text((x + 125, y - 16), "segmented dome petals / ribs", font=FONT_BODY, fill=INK)


def make_three_view(output_dir: Path) -> Path:
    W, H = 1800, 1380
    img = Image.new("RGBA", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    d.text((60, 45), "Dome Cathedral - Papercraft Planning Views", font=FONT_H1, fill=INK)
    d.text((60, 96), "Front controls dome profile; side controls drum depth; top footprint controls circular ring approximation.", font=FONT_BODY, fill=MUTED)
    for title, x in [("Front elevation", 70), ("Side depth", 670), ("Top footprint", 1270)]:
        d.rounded_rectangle((x, 165, x + 500, 1220), radius=18, outline=(205, 214, 226, 255), width=3, fill=PAPER)
        d.text((x + 25, 197), title, font=FONT_H2, fill=INK)
        d.line((x + 25, 240, x + 475, 240), fill=(226, 232, 240, 255), width=3)
    draw_dome(d, 320, 810, 170, 155)
    draw_lantern(d, 320, 655)
    draw_column_row(d, (160, 810, 480, 965), count=9)
    polygon(d, [(130, 1095), (320, 970), (510, 1095), (540, 1175), (100, 1175)], fill=ROOF, outline=INK, width=4)
    d.rectangle((120, 1175, 535, 1215), fill=(235, 232, 215, 255), outline=INK, width=3)
    draw_dome(d, 880, 720, 115, 150)
    d.rectangle((775, 720, 985, 870), fill=STONE, outline=INK, width=4)
    d.rectangle((760, 1085, 1000, 1135), fill=(235, 232, 215, 255), outline=INK, width=3)
    dashed(d, (880, 550), (880, 1135), width=2)
    # Top footprint: 12-sided ring and base.
    cx, cy, r = 1500, 635, 165
    pts = [(int(cx + math.cos(2 * math.pi * i / 12) * r), int(cy + math.sin(2 * math.pi * i / 12) * r)) for i in range(12)]
    polygon(d, pts, fill=STONE, outline=INK, width=4)
    inner = [(int(cx + math.cos(2 * math.pi * i / 12) * (r - 55)), int(cy + math.sin(2 * math.pi * i / 12) * (r - 55))) for i in range(12)]
    line(d, inner + [inner[0]], fill=STONE_DARK, width=3)
    d.rectangle((1320, 820, 1680, 910), fill=(235, 232, 215, 255), outline=INK, width=3)
    d.text((1305, 945), "12-sided drum ring + petal dome", font=FONT_SMALL, fill=MUTED)
    out = output_dir / "dome_cathedral_three_view_planning_sketch.png"
    img.convert("RGB").save(out, quality=95)
    return out


def make_sketch_pack(image_path: Path, output_dir: Path) -> dict[str, Any]:
    source = Image.open(image_path).convert("RGB")
    source_thumb = ImageOps.contain(source, (560, 700), Image.Resampling.LANCZOS)
    source_thumb.save(output_dir / "source_image_thumb.png")
    W, H, scale = 1700, 2100, 2
    structural = Image.new("RGBA", (W, H), PAPER)
    d = ImageDraw.Draw(structural)
    d.text((80, 58), "Dome Cathedral - Structural Sketch", font=FONT_H1, fill=INK)
    d.text((80, 112), "Abstracted as lower roof base + column drum + segmented dome petals + lantern tower.", font=FONT_BODY, fill=MUTED)
    parts = draw_dome_cathedral_shape(d, numbered=False)
    draw_sketch_legend(d, 70, 1915)
    structural_path = output_dir / "dome_cathedral_structural_sketch.png"
    structural.resize((W * scale, H * scale), Image.Resampling.LANCZOS).convert("RGB").save(structural_path, quality=95)
    numbered = Image.new("RGBA", (W, H), PAPER)
    d = ImageDraw.Draw(numbered)
    d.text((80, 58), "Dome Cathedral - Numbered Semantic Parts", font=FONT_H1, fill=INK)
    d.text((80, 112), "Semantic part map before CAD-style panel layout and RAG-guided paper engineering.", font=FONT_BODY, fill=MUTED)
    draw_dome_cathedral_shape(d, numbered=True)
    numbered_path = output_dir / "dome_cathedral_numbered_parts_sketch.png"
    numbered.resize((W * scale, H * scale), Image.Resampling.LANCZOS).convert("RGB").save(numbered_path, quality=95)
    three = make_three_view(output_dir)
    contact = Image.new("RGB", (2300, 1450), (246, 248, 251))
    cd = ImageDraw.Draw(contact)
    cd.text((60, 45), "Dome cathedral abstraction sheet", font=FONT_H1, fill=INK)
    for (name, path), pos in zip(
        [("source", output_dir / "source_image_thumb.png"), ("structural sketch", structural_path), ("numbered parts", numbered_path), ("three-view plan", three)],
        [(70, 150), (570, 150), (1120, 150), (1670, 150)],
    ):
        im = Image.open(path).convert("RGB")
        thumb = ImageOps.contain(im, (480, 1030), Image.Resampling.LANCZOS)
        contact.paste(thumb, pos)
        cd.text((pos[0], pos[1] + thumb.height + 25), name, font=FONT_BODY, fill=INK)
    contact_path = output_dir / "dome_cathedral_sketch_contact_sheet.png"
    contact.save(contact_path, quality=95)
    manifest = {
        "input_image": str(image_path),
        "part_count": len(parts),
        "parts": [{"id": i + 1, "name": name, "poly": payload["poly"]} for i, (name, payload) in enumerate(parts.items())],
        "outputs": [str(structural_path), str(numbered_path), str(three), str(contact_path)],
        "design_note": "Dome cathedral should use drum shell, segmented dome petals, lantern tower and alignment rings.",
    }
    (output_dir / "sketch_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def build_query_packet(manifest: dict[str, Any], output_dir: Path) -> Path:
    query = {
        "object_type": "dome_cathedral_basilica",
        "image_part_segmentation": {
            "source": "structural_sketch",
            "parts": manifest["parts"],
            "semantic_groups": {
                "structure": ["lower roof/base shell", "column drum shell", "segmented dome shell", "lantern tower shell"],
                "local_depth": ["gold spire cap", "dome internal ribs", "drum alignment ring"],
                "applique": ["column arcade applique", "dome rib strips", "upper window band"],
            },
        },
        "mesh_analysis": {
            "source": "sketch_structural_proxy_before_mesh",
            "quality": "clean_abstracted_massing",
            "mass_graph": [
                {"id": "lower_roof_base", "type": "long_hall simple_roof_or_cap display_base", "height_ratio": 0.25},
                {"id": "column_drum", "type": "octagonal_drum round_or_curved repeated_window_appliques", "facet_count": 12},
                {"id": "main_dome", "type": "dome segmented_dome dome_petals round_or_curved", "petal_count": 12},
                {"id": "lantern", "type": "rectangular_tower_shell cylindrical_tower_shell roof_cap_with_tabs", "height_ratio": 0.28},
                {"id": "spire", "type": "spire four_facet_spire gold_cap", "height_ratio": 0.08},
            ],
            "failure_modes": ["single_image_depth_estimation", "dome_must_be_rebuilt_as_petals_not_raw_mesh_triangles"],
        },
        "style_features": {
            "archetype": "architecture_other",
            "roof_type": ["dome", "segmented_dome", "spire", "roof_cap_with_tabs"],
            "facade_detail_density": "high",
            "needs_internal_support": True,
            "preferred_templates": [
                "dome_petals",
                "segmented_dome",
                "octagonal_drum",
                "internal_roof_rib",
                "long_nave_box",
                "repeated_window_appliques",
                "window_applique_grid",
                "facade_texture_panel",
                "four_facet_spire",
                "roof_cap_with_tabs",
                "display_base",
                "alignment_slot",
            ],
        },
    }
    out = output_dir / "rag_query_from_dome_sketch.json"
    out.write_text(json.dumps(query, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def run_rag(query_path: Path, kb_dir: Path, output_dir: Path) -> dict[str, Any]:
    raw = output_dir / "rag_result_raw.json"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "query_papercraft_rag_kb.py"), "--query", str(query_path), "--kb-dir", str(kb_dir), "--top-k", "60", "--output", str(raw)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    result = json.loads(raw.read_text(encoding="utf-8"))
    result["retrieved_cases"] = rerank_dome_cases(result.get("retrieved_cases", []))
    result["rerank_note"] = "Dome cathedral rerank: prioritize Saint Peter/Florence/Sultan Ahmet/Temple of Heaven/Taj Mahal style dome-petal and octagonal-drum templates."
    reranked = output_dir / "rag_result_reranked.json"
    reranked.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def rerank_dome_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for case in cases:
        title = str(case.get("title", "")).lower()
        classification = str(case.get("classification", ""))
        tags = set(case.get("structure_tags", []) or [])
        templates = set(case.get("template_candidates", []) or [])
        score = float(case.get("score", 0.0))
        bonus = 0.0
        if "saint peter" in title or "basilica" in title:
            bonus += 1.15
        if "florence cathedral" in title:
            bonus += 0.95
        if "sultan ahmet" in title or "temple of heaven" in title or "taj mahal" in title:
            bonus += 0.78
        if "dome" in tags:
            bonus += 0.48
        if "round_or_curved" in tags:
            bonus += 0.22
        if {"dome_petals", "segmented_dome"} & templates:
            bonus += 0.42
        if "octagonal_drum" in templates:
            bonus += 0.34
        if {"internal_roof_rib", "repeated_window_appliques"} & templates:
            bonus += 0.18
        if "spire" in tags or {"four_facet_spire", "roof_cap_with_tabs"} & templates:
            bonus += 0.12
        if "tower_vertical" in classification or "scene_diorama" in classification:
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
        "version": "dome_cathedral_sketch_rag_v1",
        "principle": "Build the basilica as a faceted drum plus segmented dome petals; columns/ribs/windows are separate applique strips.",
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
            {"code": "A1", "name": "lower roof/base shell", "layer": "L1_main_structure"},
            {"code": "A2", "name": "12-facet column drum shell", "layer": "L1_main_structure"},
            {"code": "A3", "name": "segmented dome petal shell", "layer": "L1_main_structure"},
            {"code": "A4", "name": "lantern tower shell", "layer": "L1_main_structure"},
            {"code": "P1", "name": "gold spire cap", "layer": "L1_main_structure"},
            {"code": "C1", "name": "column arcade applique", "layer": "L4_visual_appliques"},
            {"code": "C2", "name": "dome rib applique strips", "layer": "L4_visual_appliques"},
            {"code": "C3", "name": "upper window band applique", "layer": "L4_visual_appliques"},
            {"code": "S1", "name": "display base with dome footprint", "layer": "L2_connection_system"},
            {"code": "S2", "name": "dome internal ribs", "layer": "L2_connection_system"},
            {"code": "S3", "name": "drum alignment ring", "layer": "L2_connection_system"},
        ],
        "assembly_order": [
            "Score all dashed fold lines before cutting.",
            "Build A1 lower roof/base shell and glue it to S1 footprint.",
            "Fold A2 into a 12-facet drum; attach C1 column arcade before closing if easier.",
            "Insert S3 alignment ring inside the drum and glue A2 onto A1.",
            "Pre-curve A3 dome petals, then glue petal edges around the drum top in order.",
            "Add S2 internal ribs under the dome before the last petal closes.",
            "Build A4 lantern tower, attach P1 gold spire cap, then glue it to the dome apex.",
            "Attach C2 rib strips and C3 upper window band after the dome is stable.",
        ],
        "official_style_rules_applied": [
            "Dome cases guide segmented petal design instead of raw hemisphere mesh unfolding.",
            "Octagonal/12-facet drum approximates the round column base for buildability.",
            "Column arcade and window bands are separate appliques, not main shell texture.",
            "Internal ribs and alignment ring are mandatory because the dome is load-bearing.",
            "Background sky and foreground roofs are simplified, not treated as building parts.",
        ],
    }


def draw_drum_net(draw: ImageDraw.ImageDraw, x: int, y: int, panel_w: int, h: int, glue: GlueNumbers) -> tuple[int, int, int, int]:
    total_w = panel_w * 12
    r = (x, y, x + total_w, y + h)
    rect(draw, r, STONE, CUT, 4)
    draw_stone_texture(draw, r, step=34)
    for i in range(1, 12):
        xx = x + i * panel_w
        dashed(draw, (xx, y), (xx, y + h), width=2)
    # Columns.
    for i in range(12):
        cx = x + i * panel_w + panel_w // 2
        draw.rectangle((cx - 9, y + 46, cx + 9, y + h - 36), fill=(240, 235, 220, 255), outline=STONE_DARK, width=2)
        draw.ellipse((cx - 15, y + 30, cx + 15, y + 58), fill=STONE, outline=STONE_DARK, width=2)
    add_tab(draw, "left", r, glue, length=42)
    add_tab(draw, "right", r, glue, length=42)
    part_label(draw, x + 12, y + 12, "A2", "12-facet column drum shell", RED)
    return r


def draw_dome_petals(draw: ImageDraw.ImageDraw, x: int, y: int, count: int, glue: GlueNumbers) -> None:
    petal_w, petal_h = 145, 455
    for i in range(count):
        px = x + (i % 6) * (petal_w + 22)
        py = y + (i // 6) * (petal_h + 90)
        pts = [(px, py + petal_h), (px + petal_w, py + petal_h), (px + petal_w - 28, py + 135), (px + petal_w // 2, py), (px + 28, py + 135)]
        polygon(draw, pts, fill=DOME, outline=CUT, width=4)
        line(draw, [(px + petal_w // 2, py), (px + petal_w // 2, py + petal_h)], fill=DOME_RIB, width=3)
        dashed(draw, (px + 28, py + 135), (px, py + petal_h), width=2)
        dashed(draw, (px + petal_w - 28, py + 135), (px + petal_w, py + petal_h), width=2)
        marker(draw, px + petal_w // 2, py + petal_h + 26, glue.next(), BLUE)
    part_label(draw, x + 12, y - 45, "A3", "segmented dome petals x12", BLUE)


def draw_box_net(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, dpt: int, code: str, name: str, glue: GlueNumbers, fill=STONE) -> None:
    front = (x + dpt, y + dpt, x + dpt + w, y + dpt + h)
    left = (x, y + dpt, x + dpt, y + dpt + h)
    right = (x + dpt + w, y + dpt, x + dpt + w + dpt, y + dpt + h)
    back = (x + dpt + w + dpt, y + dpt, x + dpt + w + dpt + w, y + dpt + h)
    top = (x + dpt, y, x + dpt + w, y + dpt)
    bottom = (x + dpt, y + dpt + h, x + dpt + w, y + dpt + h + dpt)
    for rr in [left, front, right, back, top, bottom]:
        rect(draw, rr, fill, CUT, 4)
        if fill == STONE:
            draw_stone_texture(draw, rr, step=36)
    for p0, p1 in [
        ((front[0], front[1]), (front[0], front[3])),
        ((front[2], front[1]), (front[2], front[3])),
        ((front[0], front[1]), (front[2], front[1])),
        ((front[0], front[3]), (front[2], front[3])),
    ]:
        dashed(draw, p0, p1, width=3)
    for edge, rr in [("left", left), ("right", back), ("top", top), ("bottom", bottom)]:
        add_tab(draw, edge, rr, glue, length=42)
    part_label(draw, front[0] + 12, front[1] + 12, code, name, RED)


def draw_lantern_net(draw: ImageDraw.ImageDraw, x: int, y: int, glue: GlueNumbers) -> None:
    draw_box_net(draw, x, y, 280, 360, 90, "A4", "lantern tower shell", glue, fill=STONE)
    for i in range(4):
        wx = x + 110 + i * 70
        draw.rectangle((wx, y + 155, wx + 32, y + 360), fill=(55, 58, 55, 255), outline=STONE_DARK, width=2)
    # gold cap
    pts = [(x + 465, y + 450), (x + 645, y + 450), (x + 555, y + 170)]
    polygon(draw, pts, fill=(226, 209, 154, 255), outline=CUT, width=4)
    add_tab(draw, "left", (x + 465, y + 170, x + 645, y + 450), glue, length=36)
    part_label(draw, x + 472, y + 466, "P1", "gold spire cap", BLUE)


def draw_flat_applique(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int], code: str, name: str, glue: GlueNumbers, *, kind: str) -> None:
    if kind == "columns":
        draw_column_row(draw, r, count=16)
    elif kind == "ribs":
        rect(draw, r, (235, 244, 242, 255), DOME_RIB, 4)
        for x in range(r[0] + 25, r[2] - 20, 72):
            draw.line((x, r[3], x + 45, r[1]), fill=DOME_RIB, width=3)
    else:
        rect(draw, r, (222, 216, 196, 255), STONE_DARK, 4)
        for x in range(r[0] + 30, r[2] - 30, 70):
            draw.rectangle((x, r[1] + 18, x + 28, r[3] - 18), fill=SHADOW, outline=STONE_DARK, width=2)
    add_tab(draw, "left", r, glue, length=34)
    add_tab(draw, "right", r, glue, length=34)
    part_label(draw, r[0] + 10, r[1] + 10, code, name, BLUE)


def make_proxy_preview(output_dir: Path) -> Path:
    img = Image.new("RGBA", (1500, 1250), (246, 248, 251, 255))
    d = ImageDraw.Draw(img)
    d.text((55, 35), "Assembled proxy - dome cathedral", font=FONT_H1, fill=INK)
    polygon(d, [(380, 920), (600, 790), (850, 920), (1100, 795), (1320, 920), (1360, 1060), (335, 1060)], fill=ROOF, outline=CUT, width=5)
    draw_column_row(d, (510, 615, 1190, 790), count=14)
    draw_dome(d, 850, 615, 320, 285)
    draw_lantern(d, 850, 335)
    polygon(d, [(260, 1060), (1440, 1060), (1510, 1150), (190, 1150)], fill=(235, 232, 215, 255), outline=CUT, width=5)
    d.text((60, 1180), "Proxy: base shell + faceted column drum + segmented dome petals + lantern tower + spire.", font=FONT_BODY, fill=MUTED)
    out = output_dir / "dome_cathedral_assembled_proxy_preview.png"
    img.convert("RGB").save(out, quality=95)
    return out


def make_print_pages(spec: dict[str, Any], output_dir: Path) -> list[Path]:
    glue = GlueNumbers()
    pages: list[Image.Image] = []

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 1 - Base Shell and Column Drum", 1, "Drum is faceted into 12 panels for buildability.")
    draw_box_net(d, 120, 360, 700, 360, 160, "A1", "lower roof/base shell", glue, fill=ROOF)
    draw_drum_net(d, 130, 1280, 165, 330, glue)
    d.text((150, 1760), "RAG rule: round drum becomes 12 flat panels; column arcade is also provided as applique C1.", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 2 - Segmented Dome Petals", 2, "Pre-curve each petal before gluing around the drum ring.")
    draw_dome_petals(d, 170, 380, 12, glue)
    for i, y in enumerate([1880, 2030, 2180], start=1):
        rect(d, (170, y, 1370, y + 70), (245, 248, 250, 255), DOME_RIB, 3)
        dashed(d, (290, y + 35), (1250, y + 35), width=2)
        part_label(d, 185, y + 15, f"S2-{i}", "dome internal rib", RED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 3 - Lantern, Spire and Facade Appliques", 3, "Small details attach after the dome is stable.")
    draw_lantern_net(d, 150, 330, glue)
    draw_flat_applique(d, (150, 1180, 1960, 1360), "C1", "column arcade applique", glue, kind="columns")
    draw_flat_applique(d, (150, 1510, 1640, 1660), "C2", "dome rib applique strip", glue, kind="ribs")
    draw_flat_applique(d, (150, 1810, 1450, 1930), "C3", "upper window band applique", glue, kind="windows")
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 4 - Base, Ring and Alignment", 4, "Support parts keep the dome centered and prevent sagging.")
    base = (240, 350, 1840, 1780)
    rect(d, base, (235, 232, 215, 255), CUT, 5)
    d.text((280, 390), "S1 display base with dome footprint", font=FONT_H2, fill=INK)
    cx, cy, rr = 1040, 970, 330
    pts = [(int(cx + math.cos(2 * math.pi * i / 12) * rr), int(cy + math.sin(2 * math.pi * i / 12) * rr)) for i in range(12)]
    line(d, pts + [pts[0]], fill=RED, width=4)
    inner = [(int(cx + math.cos(2 * math.pi * i / 12) * (rr - 95)), int(cy + math.sin(2 * math.pi * i / 12) * (rr - 95))) for i in range(12)]
    line(d, inner + [inner[0]], fill=BLUE, width=4)
    d.text((720, 650), "A2 drum footprint", font=FONT_BODY, fill=RED)
    d.text((760, 1260), "S3 alignment ring", font=FONT_BODY, fill=BLUE)
    for i, y in enumerate([1960, 2145, 2330], start=1):
        rect(d, (250, y, 1250, y + 110), (245, 248, 250, 255), STONE_DARK, 3)
        dashed(d, (350, y + 55), (1140, y + 55), width=2)
        part_label(d, 265, y + 12, f"S3-{i}", "drum alignment strip", RED)
    pages.append(p)

    paths = []
    for idx, page in enumerate(pages, start=1):
        path = output_dir / f"print_sheet_{idx:02d}.png"
        page.convert("RGB").save(path, quality=95)
        paths.append(path)
    make_pdf(paths, output_dir / "printable_net_dome_cathedral_rag.pdf")
    return paths


def make_instruction_pages(spec: dict[str, Any], output_dir: Path) -> list[Path]:
    structural = Image.open(output_dir / "dome_cathedral_structural_sketch.png").convert("RGB")
    numbered = Image.open(output_dir / "dome_cathedral_numbered_parts_sketch.png").convert("RGB")
    three = Image.open(output_dir / "dome_cathedral_three_view_planning_sketch.png").convert("RGB")
    proxy = Image.open(output_dir / "dome_cathedral_assembled_proxy_preview.png").convert("RGB")
    pages = []

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 1 - Design Basis", 5, "Latest scheme: structural sketch + dome-specific RAG + layered official-style parts.")
    paste_fit(p, structural, (130, 250, 1030, 1750))
    paste_fit(p, proxy, (1190, 310, 2280, 1320))
    d.text((1190, 1390), "Layer logic", font=FONT_H2, fill=INK)
    for i, text in enumerate(spec["official_style_rules_applied"]):
        d.text((1190, 1450 + i * 45), f"- {text}", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 2 - RAG References Used", 6, "RAG reranked toward dome-petal and drum-shell official PDF knowledge.")
    y = 250
    for i, ref in enumerate(spec["rag_references"][:6], start=1):
        box = (150, y, 2320, y + 290)
        d.rounded_rectangle(box, radius=18, outline=(215, 223, 235, 255), width=3, fill=(250, 252, 255, 255))
        marker(d, box[0] + 35, box[1] + 42, str(i))
        d.text((box[0] + 80, box[1] + 25), f"{ref['contents_id']} - {ref['title']}", font=FONT_H2, fill=INK)
        d.text((box[0] + 80, box[1] + 75), f"{ref['classification']} / reranked score: {ref['score']}", font=FONT_BODY, fill=MUTED)
        d.text((box[0] + 80, box[1] + 118), "Reuse: " + ", ".join(ref.get("reuse", [])[:7]), font=FONT_BODY, fill=INK)
        patterns = ", ".join(ref.get("learned_patterns", [])[:4]) or "case-level dome/drum style"
        d.text((box[0] + 80, box[1] + 160), "Patterns: " + patterns, font=FONT_BODY, fill=MUTED)
        y += 330
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 3 - Assembly Sequence", 7, "Build drum and support ring before closing dome petals.")
    y = 270
    for i, step in enumerate(spec["assembly_order"], start=1):
        marker(d, 170, y + 22, str(i))
        d.text((220, y), step, font=FONT_BODY, fill=INK)
        y += 95
    paste_fit(p, numbered, (220, 1060, 1110, 2500))
    paste_fit(p, three, (1250, 1110, 2290, 1850))
    d.text((1250, 1940), "Critical checks before final glue", font=FONT_H2, fill=INK)
    for i, text in enumerate(["The 12-facet drum closes cleanly without twist.", "S3 ring is inside the drum before dome petals attach.", "Dome petals meet at the apex before A4 lantern is glued.", "C2 rib strips align to petal seams, not to image pixels."]):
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
    d.text((150, 2910), "This is a software-side official-style pack. The segmented dome still needs physical print-cut-glue validation.", font=FONT_BODY, fill=MUTED)
    pages.append(p)
    paths = []
    for idx, page in enumerate(pages, start=1):
        path = output_dir / f"instruction_page_{idx:02d}.png"
        page.convert("RGB").save(path, quality=95)
        paths.append(path)
    make_pdf(paths, output_dir / "assembly_instructions_dome_cathedral_rag.pdf")
    return paths


def make_contact_sheet(output_dir: Path) -> Path:
    sheet = Image.new("RGB", (2400, 1600), (246, 248, 251))
    d = ImageDraw.Draw(sheet)
    d.text((60, 40), "Dome cathedral sketch-RAG papercraft pack", font=FONT_H1, fill=INK)
    items = [
        ("source", output_dir / "source_image_thumb.png"),
        ("structural sketch", output_dir / "dome_cathedral_structural_sketch.png"),
        ("assembled proxy", output_dir / "dome_cathedral_assembled_proxy_preview.png"),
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
    out = output_dir / "dome_cathedral_rag_overview_contact_sheet.png"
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

    add_box("lower_roof_base", (4.0, 2.0, 0.55), (0, 0, 0.35), color=(177, 189, 186, 255))
    drum = trimesh.creation.cylinder(radius=1.45, height=0.9, sections=12)
    drum.apply_translation((0, 0, 1.1))
    drum.visual.vertex_colors = (232, 226, 209, 255)
    scene.add_geometry(drum, node_name="12_facet_drum")
    dome = trimesh.creation.uv_sphere(radius=1.45, count=[16, 8])
    dome.apply_scale((1, 1, 0.55))
    dome.apply_translation((0, 0, 1.85))
    dome.visual.vertex_colors = (202, 211, 205, 255)
    scene.add_geometry(dome, node_name="segmented_dome_proxy")
    lantern = trimesh.creation.cylinder(radius=0.35, height=0.9, sections=8)
    lantern.apply_translation((0, 0, 2.85))
    lantern.visual.vertex_colors = (232, 226, 209, 255)
    scene.add_geometry(lantern, node_name="lantern")
    spire = trimesh.creation.cone(radius=0.18, height=0.55, sections=5)
    spire.apply_translation((0, 0, 3.55))
    spire.visual.vertex_colors = (226, 209, 154, 255)
    scene.add_geometry(spire, node_name="gold_spire")
    add_box("display_base", (4.8, 2.5, 0.12), (0, 0, 0.02), color=(235, 232, 215, 255))
    out = output_dir / "dome_cathedral_proxy.glb"
    scene.export(out)
    return out


def write_report(output_dir: Path, spec: dict[str, Any], glb: Path | None) -> None:
    lines = [
        "# Dome cathedral sketch-RAG papercraft report",
        "",
        "## Method",
        "",
        "- Input image is converted into a dome-cathedral structural sketch.",
        "- RAG is reranked toward dome petal, segmented dome and octagonal drum official cases.",
        "- Paper design uses faceted drum shell, segmented dome petals, lantern tower and support rings.",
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
        "- printable_net_dome_cathedral_rag.pdf",
        "- assembly_instructions_dome_cathedral_rag.pdf",
        "- dome_cathedral_proxy.glb" if glb else "- GLB export unavailable",
        "- rendered_pdf_qa_contact_sheet.png",
        "",
        "## Risk",
        "",
        "- Real dome curvature is approximated by 12 petal panels.",
        "- The column drum is simplified to a 12-facet cylinder.",
        "- Physical build validation is required.",
    ]
    (output_dir / "dome_cathedral_rag_report.md").write_text("\n".join(lines), encoding="utf-8")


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
    (args.output_dir / "design_spec_dome_cathedral_rag.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    make_proxy_preview(args.output_dir)
    print_pages = make_print_pages(spec, args.output_dir)
    instruction_pages = make_instruction_pages(spec, args.output_dir)
    overview = make_contact_sheet(args.output_dir)
    rendered = []
    rendered += render_pdf(args.output_dir / "printable_net_dome_cathedral_rag.pdf", args.output_dir / "rendered_pdf_checks", max_pages=4)
    rendered += render_pdf(args.output_dir / "assembly_instructions_dome_cathedral_rag.pdf", args.output_dir / "rendered_pdf_checks", max_pages=4)
    qa = make_pdf_qa_contact(rendered, args.output_dir) if rendered else None
    glb = export_glb(args.output_dir)
    write_report(args.output_dir, spec, glb)
    summary = {
        "status": "dome_cathedral_sketch_rag_papercraft_generated_needs_physical_validation",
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
