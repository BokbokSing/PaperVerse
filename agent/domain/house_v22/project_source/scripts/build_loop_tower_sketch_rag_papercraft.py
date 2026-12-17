#!/usr/bin/env python3
"""Sketch + RAG papercraft generator for a loop/arch tower building."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_sketch_rag_papercraft import (  # noqa: E402
    BLUE,
    CUT,
    FOLD,
    GLASS,
    GREEN,
    INK,
    LIGHT,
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


DEFAULT_IMAGE = Path("/var/folders/wz/ss9_lqfs4dq4dx4z8k6f7d9w0000gn/T/codex-clipboard-b6d1d7c1-9acd-40dd-82b4-cb17228d48b5.png")
DEFAULT_KB = ROOT / "outputs" / "papercraft_rag_kb_v1"
DEFAULT_OUTPUT = ROOT / "outputs" / "loop_tower_sketch_rag_papercraft_v1"

FONT_H1 = font(46, True)
FONT_H2 = font(30, True)
FONT_BODY = font(22)
FONT_SMALL = font(17)
FONT_TINY = font(14)

CYAN = (0, 153, 204, 255)
STEEL = (205, 224, 228, 255)
DARK_STEEL = (74, 91, 104, 255)
SKY = (237, 248, 252, 255)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def line(draw: ImageDraw.ImageDraw, pts: list[tuple[int, int]], fill=INK, width: int = 5) -> None:
    if len(pts) >= 2:
        draw.line(pts, fill=fill, width=width, joint="curve")


def polygon(draw: ImageDraw.ImageDraw, pts: list[tuple[int, int]], fill=None, outline=INK, width: int = 5) -> None:
    draw.polygon(pts, fill=fill)
    line(draw, pts + [pts[0]], outline, width)


def draw_lattice(draw: ImageDraw.ImageDraw, poly: list[tuple[int, int]], *, color=CYAN, spacing: int = 70, width: int = 3) -> None:
    bbox = (min(x for x, _ in poly), min(y for _, y in poly), max(x for x, _ in poly), max(y for _, y in poly))
    mask = Image.new("L", (bbox[2] - bbox[0] + 1, bbox[3] - bbox[1] + 1), 0)
    md = ImageDraw.Draw(mask)
    md.polygon([(x - bbox[0], y - bbox[1]) for x, y in poly], fill=255)
    layer = Image.new("RGBA", mask.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    w, h = mask.size
    for x in range(-h, w + h, spacing):
        ld.line((x, h, x + h, 0), fill=color, width=width)
        ld.line((x, 0, x + h, h), fill=color, width=width)
    for x in range(0, w, spacing):
        ld.line((x, 0, x, h), fill=(60, 105, 120, 120), width=max(1, width - 1))
    alpha = ImageChops.multiply(layer.getchannel("A"), mask)
    layer.putalpha(alpha)
    base = getattr(draw, "_image", None)
    if base is None:
        return
    base.alpha_composite(layer, dest=(bbox[0], bbox[1]))


def label(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, color=RED) -> None:
    bbox = draw.textbbox((0, 0), text, font=FONT_SMALL)
    draw.rounded_rectangle((x, y, x + bbox[2] - bbox[0] + 24, y + 32), radius=12, fill=color)
    draw.text((x + 12, y + 7), text, font=FONT_SMALL, fill=PAPER)


def draw_loop_tower_shape(draw: ImageDraw.ImageDraw, *, numbered: bool = False) -> dict[str, Any]:
    parts: dict[str, Any] = {}
    # Front-facing abstract structure. The central void is deliberately large
    # because this is the signature paper-engineering constraint.
    left_outer = [(345, 1760), (520, 375), (705, 220), (735, 1785)]
    left_inner = [(555, 1455), (655, 720), (760, 650), (790, 1480)]
    right_outer = [(965, 1785), (990, 650), (1110, 385), (1328, 1760)]
    right_inner = [(830, 1480), (815, 650), (925, 710), (1095, 1455)]
    top_bridge = [(610, 245), (1112, 384), (990, 650), (760, 650), (655, 720), (520, 375)]
    lower_bridge = [(555, 1455), (790, 1480), (830, 1480), (1095, 1455), (1125, 1580), (520, 1580)]
    base = [(305, 1760), (1370, 1760), (1400, 1865), (250, 1865)]

    for name, poly in [
        ("A1 left leaning tower shell", left_outer),
        ("A2 right leaning tower shell", right_outer),
        ("A3 top skybridge shell", top_bridge),
        ("A4 lower link / podium shell", lower_bridge),
    ]:
        polygon(draw, poly, fill=(245, 252, 254, 255), outline=INK, width=5)
        draw_lattice(draw, poly, color=CYAN, spacing=58, width=3)
        parts[name] = {"poly": poly}

    # Inner void edge and underside panels.
    for poly in [left_inner, right_inner]:
        polygon(draw, poly, fill=(255, 255, 255, 0), outline=DARK_STEEL, width=5)
    polygon(draw, base, fill=(238, 242, 234, 255), outline=INK, width=5)
    parts["S1 display base / alignment plate"] = {"poly": base}

    # Structural seams that become fold/alignment guides.
    for y in [620, 960, 1300, 1580]:
        dashed(draw, (330, y), (1345, y), fill=(112, 125, 137, 170), width=3)
    dashed(draw, (735, 1785), (760, 650), fill=(112, 125, 137, 180), width=3)
    dashed(draw, (965, 1785), (925, 710), fill=(112, 125, 137, 180), width=3)

    # More meaningful applique zones.
    parts["C1 left facade exoskeleton applique"] = {"poly": left_outer}
    parts["C2 right facade exoskeleton applique"] = {"poly": right_outer}
    parts["C3 top bridge exoskeleton applique"] = {"poly": top_bridge}
    parts["C4 inner soffit grid applique"] = {"poly": [(760, 650), (990, 650), (925, 710), (815, 650)]}
    parts["S2 central void alignment frame"] = {"poly": [(555, 1455), (655, 720), (925, 710), (1095, 1455), (830, 1480), (790, 1480)]}
    parts["S3 internal diagonal braces"] = {"poly": [(515, 910), (630, 780), (1040, 920), (1110, 1050)]}

    if numbered:
        for i, (name, payload) in enumerate(parts.items(), start=1):
            poly = payload["poly"]
            x = int(sum(p[0] for p in poly) / len(poly))
            y = int(sum(p[1] for p in poly) / len(poly))
            label(draw, x - 95, y - 18, f"{i:02d} {name}", RED if name.startswith("A") or name.startswith("S") else BLUE)

    return parts


def make_sketch_pack(image_path: Path, output_dir: Path) -> dict[str, Any]:
    source = Image.open(image_path).convert("RGB")
    source_thumb = ImageOps.contain(source, (520, 720), Image.Resampling.LANCZOS)
    source_thumb.save(output_dir / "source_image_thumb.png")

    W, H, scale = 1700, 2100, 2
    structural = Image.new("RGBA", (W, H), PAPER)
    d = ImageDraw.Draw(structural)
    d.text((80, 58), "Loop Tower - Structural Sketch", font=FONT_H1, fill=INK)
    d.text((80, 112), "Abstracted as two leaning tower shells + top skybridge + lower link + exoskeleton appliques.", font=FONT_BODY, fill=MUTED)
    parts = draw_loop_tower_shape(d, numbered=False)
    draw_sketch_legend(d, 70, 1915)
    structural_path = output_dir / "loop_tower_structural_sketch.png"
    structural.resize((W * scale, H * scale), Image.Resampling.LANCZOS).convert("RGB").save(structural_path, quality=95)

    numbered = Image.new("RGBA", (W, H), PAPER)
    d = ImageDraw.Draw(numbered)
    d.text((80, 58), "Loop Tower - Numbered Semantic Parts", font=FONT_H1, fill=INK)
    d.text((80, 112), "Use this semantic map before CAD-style panel layout and mesh/part clustering.", font=FONT_BODY, fill=MUTED)
    draw_loop_tower_shape(d, numbered=True)
    numbered_path = output_dir / "loop_tower_numbered_parts_sketch.png"
    numbered.resize((W * scale, H * scale), Image.Resampling.LANCZOS).convert("RGB").save(numbered_path, quality=95)

    three = make_three_view(output_dir)

    contact = Image.new("RGB", (2300, 1450), (246, 248, 251))
    cd = ImageDraw.Draw(contact)
    cd.text((60, 45), "Loop tower abstraction sheet", font=FONT_H1, fill=INK)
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
    contact_path = output_dir / "loop_tower_sketch_contact_sheet.png"
    contact.save(contact_path, quality=95)

    manifest = {
        "input_image": str(image_path),
        "part_count": len(parts),
        "parts": [
            {"id": i + 1, "name": name, "poly": payload["poly"]}
            for i, (name, payload) in enumerate(parts.items())
        ],
        "outputs": [str(structural_path), str(numbered_path), str(three), str(contact_path)],
        "design_note": "Loop building should be built as a bridge/gate structure with separate exoskeleton applique sheets.",
    }
    (output_dir / "sketch_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def draw_sketch_legend(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    draw.text((x, y), "Sketch conventions", font=FONT_H2, fill=INK)
    y += 50
    draw.line((x, y, x + 100, y), fill=INK, width=5)
    draw.text((x + 125, y - 16), "solid edge / cut candidate", font=FONT_BODY, fill=INK)
    y += 45
    dashed(draw, (x, y), (x + 100, y), width=4)
    draw.text((x + 125, y - 16), "fold / alignment seam", font=FONT_BODY, fill=INK)
    y += 45
    draw.line((x, y, x + 100, y - 40), fill=CYAN, width=5)
    draw.line((x, y - 40, x + 100, y), fill=CYAN, width=5)
    draw.text((x + 125, y - 40), "blue diagonals: exterior exoskeleton applique", font=FONT_BODY, fill=INK)


def make_three_view(output_dir: Path) -> Path:
    W, H = 1800, 1180
    img = Image.new("RGBA", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    d.text((60, 45), "Loop Tower - Papercraft Planning Views", font=FONT_H1, fill=INK)
    d.text((60, 96), "Front controls the void; side controls depth; top footprint controls alignment on the base.", font=FONT_BODY, fill=MUTED)
    panel_titles = [("Front elevation", 70), ("Side depth", 670), ("Top footprint", 1270)]
    for title, x in panel_titles:
        d.rounded_rectangle((x, 165, x + 500, 1010), radius=18, outline=(205, 214, 226, 255), width=3, fill=PAPER)
        d.text((x + 25, 197), title, font=FONT_H2, fill=INK)
        d.line((x + 25, 240, x + 475, 240), fill=(226, 232, 240, 255), width=3)
    # Front.
    poly = [(145, 900), (220, 310), (330, 245), (450, 900), (370, 900), (325, 440), (280, 460), (230, 900)]
    polygon(d, poly, fill=(247, 253, 255, 255), outline=INK, width=4)
    poly2 = [(365, 900), (420, 455), (465, 440), (510, 900), (455, 900), (438, 560), (405, 540), (390, 900)]
    polygon(d, poly2, fill=(247, 253, 255, 255), outline=INK, width=4)
    polygon(d, [(245, 270), (470, 360), (438, 560), (325, 440), (280, 460), (220, 310)], fill=(247, 253, 255, 255), outline=INK, width=4)
    draw_lattice(d, [(145, 900), (220, 310), (330, 245), (450, 900)], spacing=42, width=2)
    draw_lattice(d, [(365, 900), (420, 455), (465, 440), (510, 900)], spacing=42, width=2)
    d.rectangle((130, 900, 535, 945), fill=(238, 242, 234, 255), outline=INK, width=3)
    # Side.
    d.rectangle((785, 300, 970, 895), fill=(247, 253, 255, 255), outline=INK, width=4)
    d.rectangle((755, 350, 1015, 430), fill=(247, 253, 255, 255), outline=INK, width=4)
    d.rectangle((742, 895, 1030, 945), fill=(238, 242, 234, 255), outline=INK, width=3)
    for y in [430, 570, 710]:
        dashed(d, (785, y), (970, y), width=2)
    d.text((735, 970), "use ribs inside both tower legs", font=FONT_SMALL, fill=MUTED)
    # Top.
    d.rectangle((1350, 470, 1650, 800), fill=(247, 253, 255, 255), outline=INK, width=4)
    d.rectangle((1310, 425, 1690, 505), fill=(247, 253, 255, 255), outline=INK, width=4)
    d.rectangle((1305, 800, 1695, 850), fill=(238, 242, 234, 255), outline=INK, width=3)
    dashed(d, (1500, 425), (1500, 850), width=2)
    d.text((1300, 910), "open center must remain clear", font=FONT_SMALL, fill=MUTED)
    out = output_dir / "loop_tower_three_view_planning_sketch.png"
    img.convert("RGB").save(out, quality=95)
    return out


def build_query_packet(manifest: dict[str, Any], output_dir: Path) -> Path:
    query = {
        "object_type": "loop_tower_arch_building",
        "image_part_segmentation": {
            "source": "structural_sketch",
            "parts": manifest["parts"],
            "semantic_groups": {
                "structure": ["left tower shell", "right tower shell", "top skybridge shell", "lower link shell"],
                "local_depth": ["inner soffit", "base podium", "internal braces"],
                "applique": ["exoskeleton lattice panels", "floor grid", "diagonal bracing strips"],
            },
        },
        "mesh_analysis": {
            "source": "sketch_structural_proxy_before_mesh",
            "quality": "clean_abstracted_massing",
            "mass_graph": [
                {"id": "left_leaning_tower", "type": "tower_vertical rectangular_tower_shell leaning_leg", "height_ratio": 1.0},
                {"id": "right_leaning_tower", "type": "tower_vertical rectangular_tower_shell leaning_leg", "height_ratio": 1.0},
                {"id": "top_skybridge", "type": "bridge_or_gate long_hall flat_modern_block", "span_ratio": 0.55},
                {"id": "central_void", "type": "open_arch_void negative_space", "height_ratio": 0.55},
                {"id": "exoskeleton", "type": "dense_facade_applique facade_texture_panel diagonal_lattice", "density": "high"},
                {"id": "display_base", "type": "scene_base alignment_slot display_base"},
            ],
            "failure_modes": ["single_image_depth_estimation", "diagonal_lattice_should_not_become_raw_mesh_triangles"],
        },
        "style_features": {
            "archetype": "bridge_or_gate",
            "roof_type": ["flat_roof", "roof_cap_with_tabs"],
            "facade_detail_density": "high",
            "needs_internal_support": True,
            "preferred_templates": [
                "rectangular_tower_shell",
                "stacked_tower_segments",
                "internal_roof_rib",
                "long_nave_box",
                "display_base",
                "alignment_slot",
                "facade_texture_panel",
                "window_applique_grid",
                "repeated_window_appliques",
            ],
        },
    }
    out = output_dir / "rag_query_from_loop_sketch.json"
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
    result["retrieved_cases"] = rerank_loop_cases(result.get("retrieved_cases", []))
    result["rerank_note"] = (
        "Loop tower rerank: prioritize bridge/gate, tower vertical, modern flat block, display-base cases; "
        "use cathedral/dense facade cases only as applique density evidence."
    )
    reranked = output_dir / "rag_result_reranked.json"
    reranked.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def rerank_loop_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for case in cases:
        title = str(case.get("title", "")).lower()
        classification = str(case.get("classification", ""))
        tags = set(case.get("structure_tags", []) or [])
        templates = set(case.get("template_candidates", []) or [])
        score = float(case.get("score", 0.0))
        bonus = 0.0
        if "tower bridge" in title:
            bonus += 1.15
        if classification == "tower_vertical":
            bonus += 0.62
        if "bridge_or_gate" in tags:
            bonus += 0.54
        if "eiffel" in title:
            bonus += 0.34
        if "metropolitan government" in title or "building" == title.strip():
            bonus += 0.55
        if classification == "scene_diorama":
            bonus += 0.28
        if {"rectangular_tower_shell", "stacked_tower_segments"} & templates:
            bonus += 0.24
        if {"display_base", "alignment_slot"} & templates:
            bonus += 0.18
        if {"facade_texture_panel", "window_applique_grid"} & templates:
            bonus += 0.14
        if "spire" in tags or "dome" in tags or classification == "religious_building":
            bonus -= 0.28
        case = dict(case)
        case["base_score"] = case.get("score", 0.0)
        case["rerank_bonus"] = round(bonus, 4)
        case["score"] = round(score + bonus, 4)
        output.append(case)
    return sorted(output, key=lambda row: row["score"], reverse=True)


def design_spec(rag: dict[str, Any]) -> dict[str, Any]:
    refs = rag.get("retrieved_cases", [])[:6]
    return {
        "version": "loop_tower_sketch_rag_v1",
        "principle": "Build the loop as a bridge/gate frame; keep diagonal exoskeleton as separate applique strips/panels.",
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
            {"code": "A1", "name": "left leaning tower shell", "layer": "L1_main_structure"},
            {"code": "A2", "name": "right leaning tower shell", "layer": "L1_main_structure"},
            {"code": "A3", "name": "top skybridge shell", "layer": "L1_main_structure"},
            {"code": "A4", "name": "lower link / podium shell", "layer": "L1_main_structure"},
            {"code": "B1", "name": "inner soffit panel", "layer": "L3_local_components"},
            {"code": "C1", "name": "left exoskeleton lattice applique", "layer": "L4_visual_appliques"},
            {"code": "C2", "name": "right exoskeleton lattice applique", "layer": "L4_visual_appliques"},
            {"code": "C3", "name": "top bridge lattice applique", "layer": "L4_visual_appliques"},
            {"code": "C4", "name": "floor grid applique strips", "layer": "L4_visual_appliques"},
            {"code": "D1", "name": "diagonal brace strip set", "layer": "L3_local_components"},
            {"code": "S1", "name": "display base with footprints", "layer": "L2_connection_system"},
            {"code": "S2", "name": "inner void alignment frame", "layer": "L2_connection_system"},
            {"code": "S3", "name": "tower internal ribs", "layer": "L2_connection_system"},
            {"code": "S4", "name": "skybridge underside brace", "layer": "L2_connection_system"},
        ],
        "assembly_order": [
            "Score all dashed fold lines before cutting.",
            "Build A1 and A2 tower shells separately; insert S3 ribs before closing.",
            "Glue A1/A2 onto S1 base footprints and check the central void angle.",
            "Build A3 top skybridge shell and attach it across the two tower tops using matching glue numbers.",
            "Add A4 lower link / podium shell to lock the legs at the bottom.",
            "Attach B1 inner soffit and S4 underside brace to keep the top bridge from sagging.",
            "Attach C1/C2/C3 lattice appliques after the frame is square.",
            "Add D1 diagonal brace strips last, trimming if needed around the central void.",
        ],
        "official_style_rules_applied": [
            "Bridge/gate frame from Tower Bridge style retrieval.",
            "Rectangular tower-shell and internal-rib strategy from tower cases.",
            "Display base and alignment slots from diorama cases.",
            "Exterior detail is separate lattice applique, not raw triangle mesh unfold.",
            "Numbered glue markers and staged instructions follow official PDF patterns.",
        ],
    }


def draw_lattice_rect(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int], spacing: int = 70, color=CYAN) -> None:
    rect(draw, r, (238, 252, 255, 255), color, 4)
    x0, y0, x1, y1 = r
    for x in range(x0 - (y1 - y0), x1, spacing):
        draw.line((x, y1, x + (y1 - y0), y0), fill=color, width=3)
        draw.line((x, y0, x + (y1 - y0), y1), fill=color, width=3)
    for x in range(x0 + spacing // 2, x1, spacing):
        draw.line((x, y0, x, y1), fill=(70, 110, 130, 130), width=2)
    for y in range(y0 + spacing // 2, y1, spacing):
        draw.line((x0, y, x1, y), fill=(70, 110, 130, 130), width=2)


def draw_skew_shell_net(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, side: int, code: str, name: str, lean: int, glue: GlueNumbers) -> None:
    front = [(x + side + lean, y), (x + side + w + lean, y), (x + side + w, y + h), (x + side, y + h)]
    left = [(x + lean, y), (x + side + lean, y), (x + side, y + h), (x, y + h)]
    right = [(x + side + w + lean, y), (x + side + w + side + lean, y), (x + side + w + side, y + h), (x + side + w, y + h)]
    back = [(x + side + w + side + lean, y), (x + side + w + side + w + lean, y), (x + side + w + side + w, y + h), (x + side + w + side, y + h)]
    top = [(x + side + lean, y - side), (x + side + w + lean, y - side), (x + side + w + lean, y), (x + side + lean, y)]
    bottom = [(x + side, y + h), (x + side + w, y + h), (x + side + w, y + h + side), (x + side, y + h + side)]
    for panel in [left, front, right, back, top, bottom]:
        polygon(draw, panel, fill=(246, 253, 255, 255), outline=CUT, width=4)
    draw_lattice(draw, front, color=CYAN, spacing=58, width=3)
    draw_lattice(draw, back, color=(116, 180, 200, 170), spacing=75, width=2)
    for p0, p1 in [
        (front[0], front[3]),
        (front[1], front[2]),
        (front[0], front[1]),
        (front[3], front[2]),
    ]:
        dashed(draw, p0, p1, width=3)
    bbox_front = (min(x for x, _ in front), min(y for _, y in front), max(x for x, _ in front), max(y for _, y in front))
    part_label(draw, bbox_front[0] + 12, bbox_front[1] + 12, code, name, RED)
    # Simplified official-style tabs along outer panels.
    for px, py in [(left[0][0] - 32, (left[0][1] + left[3][1]) // 2), (back[1][0] + 32, (back[1][1] + back[2][1]) // 2), ((top[0][0] + top[1][0]) // 2, top[0][1] - 26), ((bottom[0][0] + bottom[1][0]) // 2, bottom[3][1] + 26)]:
        marker(draw, int(px), int(py), glue.next())


def draw_rect_shell_net(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, d: int, code: str, name: str, glue: GlueNumbers, lattice=True) -> None:
    front = (x + d, y + d, x + d + w, y + d + h)
    left = (x, y + d, x + d, y + d + h)
    right = (x + d + w, y + d, x + d + w + d, y + d + h)
    back = (x + d + w + d, y + d, x + d + w + d + w, y + d + h)
    top = (x + d, y, x + d + w, y + d)
    bottom = (x + d, y + d + h, x + d + w, y + d + h + d)
    for r in [left, front, right, back, top, bottom]:
        rect(draw, r, (246, 253, 255, 255), CUT, 4)
    for p0, p1 in [
        ((front[0], front[1]), (front[0], front[3])),
        ((front[2], front[1]), (front[2], front[3])),
        ((front[0], front[1]), (front[2], front[1])),
        ((front[0], front[3]), (front[2], front[3])),
    ]:
        dashed(draw, p0, p1, width=3)
    if lattice:
        draw_lattice_rect(draw, front, spacing=58)
    for edge, r in [("left", left), ("right", back), ("top", top), ("bottom", bottom)]:
        add_tab(draw, edge, r, glue, length=46)
    part_label(draw, front[0] + 12, front[1] + 12, code, name, RED)


def draw_applique_panel(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int], code: str, name: str, glue: GlueNumbers, *, long=False) -> None:
    draw_lattice_rect(draw, r, spacing=55 if long else 45)
    add_tab(draw, "left", r, glue, length=38)
    add_tab(draw, "right", r, glue, length=38)
    part_label(draw, r[0] + 10, r[1] + 10, code, name, BLUE)


def make_proxy_preview(output_dir: Path) -> Path:
    img = Image.new("RGBA", (1500, 1250), (246, 248, 251, 255))
    d = ImageDraw.Draw(img)
    d.text((55, 35), "Assembled proxy - loop tower frame", font=FONT_H1, fill=INK)
    left = [(380, 1030), (510, 260), (650, 160), (660, 1030)]
    right = [(870, 1030), (850, 520), (980, 300), (1180, 1030)]
    top = [(600, 170), (985, 300), (850, 520), (660, 520), (510, 260)]
    base = [(315, 1030), (1235, 1030), (1290, 1120), (260, 1120)]
    for poly in [left, right, top]:
        polygon(d, poly, fill=(242, 252, 255, 255), outline=INK, width=5)
        draw_lattice(d, poly, color=CYAN, spacing=58, width=3)
    polygon(d, base, fill=(238, 242, 234, 255), outline=INK, width=5)
    d.text((60, 1138), "Structure: two leaning tower shells + top skybridge. Details: separate lattice appliques and brace strips.", font=FONT_BODY, fill=MUTED)
    out = output_dir / "loop_tower_assembled_proxy_preview.png"
    img.convert("RGB").save(out, quality=95)
    return out


def make_print_pages(spec: dict[str, Any], output_dir: Path) -> list[Path]:
    glue = GlueNumbers()
    pages: list[Image.Image] = []

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 1 - Main Leaning Tower Shells", 1, "A1/A2 are structural; insert ribs before closing the tower tubes.")
    draw_skew_shell_net(d, 120, 420, 360, 1050, 125, "A1", "left leaning tower", -115, glue)
    draw_skew_shell_net(d, 1210, 420, 360, 1050, 125, "A2", "right leaning tower", 110, glue)
    d.text((150, 1760), "Note: The skewed front panels preserve the leaning silhouette; glue numbers lock them to the base and top bridge.", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 2 - Top Bridge, Lower Link and Soffit", 2, "The bridge/gate loop is closed by A3 at the top and A4 at the bottom.")
    draw_rect_shell_net(d, 130, 360, 850, 250, 140, "A3", "top skybridge shell", glue, lattice=True)
    draw_rect_shell_net(d, 130, 1050, 900, 180, 120, "A4", "lower link / podium shell", glue, lattice=True)
    rect(d, (1350, 420, 2220, 640), (230, 236, 238, 255), CUT, 4)
    for x in range(1400, 2180, 96):
        d.line((x, 420, x + 80, 640), fill=DARK_STEEL, width=3)
    part_label(d, 1360, 430, "B1", "inner soffit panel", BLUE)
    for i, y in enumerate([890, 980, 1650, 1740], start=1):
        rect(d, (1340, y, 2210, y + 50), (245, 248, 250, 255), DARK_STEEL, 3)
        dashed(d, (1450, y + 25), (2110, y + 25), width=2)
        part_label(d, 1350, y + 8, f"S4-{i}", "skybridge brace", RED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 3 - Exoskeleton Lattice Appliques", 3, "Blue lattice panels are attached after the frame is square.")
    draw_applique_panel(d, (140, 330, 640, 1260), "C1", "left lattice applique", glue)
    draw_applique_panel(d, (790, 330, 1290, 1260), "C2", "right lattice applique", glue)
    draw_applique_panel(d, (140, 1510, 1430, 1740), "C3", "top bridge lattice applique", glue, long=True)
    for i, y in enumerate([1950, 2050, 2150, 2250], start=1):
        rect(d, (140, y, 1430, y + 45), (245, 250, 252, 255), DARK_STEEL, 3)
        d.line((140, y, 1430, y + 45), fill=CYAN, width=3)
        d.line((140, y + 45, 1430, y), fill=CYAN, width=3)
        part_label(d, 150, y + 8, f"D1-{i}", "diagonal brace strip", BLUE)
    for col in range(3):
        rect(d, (1600, 340 + col * 190, 2200, 455 + col * 190), (238, 252, 255, 255), CYAN, 3)
        for x in range(1620, 2190, 80):
            d.line((x, 340 + col * 190, x + 70, 455 + col * 190), fill=CYAN, width=2)
        part_label(d, 1610, 350 + col * 190, f"C4-{col+1}", "floor grid strip", BLUE)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 4 - Base and Internal Alignment", 4, "The base controls the open void; do not skip these supports.")
    base = (240, 350, 1840, 1780)
    rect(d, base, (234, 235, 220, 255), CUT, 5)
    d.text((280, 390), "S1 display base with angled footprints", font=FONT_H2, fill=INK)
    footprints = [
        [(540, 1450), (660, 560), (830, 500), (820, 1450)],
        [(1050, 1450), (1000, 620), (1160, 540), (1360, 1450)],
        [(710, 490), (1160, 540), (1005, 720), (830, 690)],
        [(560, 1450), (1360, 1450), (1390, 1560), (530, 1560)],
    ]
    for i, poly in enumerate(footprints, start=1):
        line(d, poly + [poly[0]], fill=[RED, BLUE, GREEN, DARK_STEEL][i - 1], width=4)
        d.text((poly[0][0] + 10, poly[0][1] - 30), f"A{i} footprint", font=FONT_SMALL, fill=[RED, BLUE, GREEN, DARK_STEEL][i - 1])
    dashed(d, (940, 500), (940, 1560), width=3)
    for i, y in enumerate([1950, 2140, 2330], start=1):
        rect(d, (250, y, 1240, y + 115), (245, 248, 250, 255), DARK_STEEL, 3)
        dashed(d, (350, y + 58), (1140, y + 58), width=2)
        part_label(d, 265, y + 12, f"S3-{i}", "tower internal rib", RED)
    rect(d, (1450, 1970, 2180, 2250), (250, 252, 252, 255), DARK_STEEL, 3)
    polygon(d, [(1520, 2200), (1810, 2030), (2110, 2200), (2110, 2250), (1520, 2250)], fill=(245, 248, 250, 255), outline=DARK_STEEL, width=3)
    part_label(d, 1465, 1985, "S2", "inner void alignment frame", RED)
    pages.append(p)

    paths = []
    for idx, page in enumerate(pages, start=1):
        path = output_dir / f"print_sheet_{idx:02d}.png"
        page.convert("RGB").save(path, quality=95)
        paths.append(path)
    make_pdf(paths, output_dir / "printable_net_loop_tower_rag.pdf")
    return paths


def make_instruction_pages(spec: dict[str, Any], output_dir: Path) -> list[Path]:
    structural = Image.open(output_dir / "loop_tower_structural_sketch.png").convert("RGB")
    numbered = Image.open(output_dir / "loop_tower_numbered_parts_sketch.png").convert("RGB")
    three = Image.open(output_dir / "loop_tower_three_view_planning_sketch.png").convert("RGB")
    proxy = Image.open(output_dir / "loop_tower_assembled_proxy_preview.png").convert("RGB")
    pages = []

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 1 - Design Basis", 5, "Latest scheme: sketch abstraction + RAG retrieval + layered papercraft generation.")
    paste_fit(p, structural, (130, 250, 1030, 1750))
    paste_fit(p, proxy, (1190, 320, 2280, 1290))
    d.text((1190, 1370), "Layer logic", font=FONT_H2, fill=INK)
    for i, text in enumerate(spec["official_style_rules_applied"]):
        d.text((1190, 1430 + i * 45), f"- {text}", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 2 - RAG References Used", 6, "RAG reranked toward bridge/gate + tower + modern building cases.")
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
    draw_header(d, "Instructions 3 - Assembly Sequence", 7, "Build the frame first; lattice goes on last.")
    y = 270
    for i, step in enumerate(spec["assembly_order"], start=1):
        marker(d, 170, y + 22, str(i))
        d.text((220, y), step, font=FONT_BODY, fill=INK)
        y += 95
    paste_fit(p, numbered, (220, 1060, 1110, 2500))
    paste_fit(p, three, (1250, 1110, 2290, 1850))
    d.text((1250, 1940), "Critical checks before final glue", font=FONT_H2, fill=INK)
    checks = [
        "The central void must remain open and symmetric.",
        "Top skybridge sits on both tower tops before lower link is glued.",
        "S3 ribs are inside the leaning tower shells.",
        "C1/C2/C3 lattice appliques align to shell seams, not to image pixels.",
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
    d.text((150, 2910), "This is a software-side official-style pack. The leaning loop frame must still be print-cut-glue tested physically.", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    paths = []
    for idx, page in enumerate(pages, start=1):
        path = output_dir / f"instruction_page_{idx:02d}.png"
        page.convert("RGB").save(path, quality=95)
        paths.append(path)
    make_pdf(paths, output_dir / "assembly_instructions_loop_tower_rag.pdf")
    return paths


def make_contact_sheet(output_dir: Path) -> Path:
    sheet = Image.new("RGB", (2400, 1600), (246, 248, 251))
    d = ImageDraw.Draw(sheet)
    d.text((60, 40), "Loop tower sketch-RAG papercraft pack", font=FONT_H1, fill=INK)
    items = [
        ("source", output_dir / "source_image_thumb.png"),
        ("structural sketch", output_dir / "loop_tower_structural_sketch.png"),
        ("assembled proxy", output_dir / "loop_tower_assembled_proxy_preview.png"),
        ("print sheet 1", output_dir / "print_sheet_01.png"),
        ("print sheet 3", output_dir / "print_sheet_03.png"),
        ("instructions", output_dir / "instruction_page_03.png"),
    ]
    positions = [(70, 145), (840, 145), (1610, 145), (70, 855), (840, 855), (1610, 855)]
    for (name, path), pos in zip(items, positions):
        im = Image.open(path).convert("RGB")
        thumb = ImageOps.contain(im, (690, 610), Image.Resampling.LANCZOS)
        sheet.paste(thumb, pos)
        d.text((pos[0], pos[1] + 625), name, font=FONT_BODY, fill=INK)
    out = output_dir / "loop_tower_rag_overview_contact_sheet.png"
    sheet.save(out, quality=95)
    return out


def export_glb(output_dir: Path) -> Path | None:
    try:
        import trimesh
    except Exception:
        return None
    scene = trimesh.Scene()

    def add_box(name: str, ext: tuple[float, float, float], loc: tuple[float, float, float], rot_z=0.0, color=(210, 245, 250, 255)) -> None:
        mesh = trimesh.creation.box(extents=ext)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(rot_z, [0, 0, 1]))
        mesh.apply_translation(loc)
        mesh.visual.vertex_colors = color
        scene.add_geometry(mesh, node_name=name)

    add_box("left_leaning_tower", (0.7, 1.0, 5.2), (-1.45, 0, 2.65), rot_z=-0.18)
    add_box("right_leaning_tower", (0.7, 1.0, 5.2), (1.45, 0, 2.65), rot_z=0.18)
    add_box("top_skybridge", (3.2, 1.05, 0.7), (0, 0, 5.1), rot_z=0.08)
    add_box("lower_link", (3.4, 0.9, 0.38), (0, 0, 0.75), rot_z=0.0, color=(230, 238, 234, 255))
    add_box("base", (4.8, 2.4, 0.14), (0, 0, 0.05), color=(220, 220, 205, 255))
    out = output_dir / "loop_tower_proxy.glb"
    scene.export(out)
    return out


def write_report(output_dir: Path, spec: dict[str, Any], glb: Path | None) -> None:
    lines = [
        "# Loop tower sketch-RAG papercraft report",
        "",
        "## Method",
        "",
        "- Input image is converted into a structural loop-tower sketch.",
        "- RAG is reranked toward bridge/gate, tower and modern-building official cases.",
        "- The fold design uses big structural shells plus separate exoskeleton lattice appliques.",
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
        "- printable_net_loop_tower_rag.pdf",
        "- assembly_instructions_loop_tower_rag.pdf",
        "- loop_tower_proxy.glb" if glb else "- GLB export unavailable",
        "- rendered_pdf_qa_contact_sheet.png",
        "",
        "## Risk",
        "",
        "- The real building has complex twisted surfaces; this pack uses faceted leaning prisms.",
        "- The blue exoskeleton is represented as appliques/brace strips, not cut-out metal mesh.",
        "- Physical build validation is required.",
    ]
    (output_dir / "loop_tower_rag_report.md").write_text("\n".join(lines), encoding="utf-8")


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
    (args.output_dir / "design_spec_loop_tower_rag.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    make_proxy_preview(args.output_dir)
    print_pages = make_print_pages(spec, args.output_dir)
    instruction_pages = make_instruction_pages(spec, args.output_dir)
    overview = make_contact_sheet(args.output_dir)
    rendered = []
    rendered += render_pdf(args.output_dir / "printable_net_loop_tower_rag.pdf", args.output_dir / "rendered_pdf_checks", max_pages=4)
    rendered += render_pdf(args.output_dir / "assembly_instructions_loop_tower_rag.pdf", args.output_dir / "rendered_pdf_checks", max_pages=4)
    qa = make_pdf_qa_contact(rendered, args.output_dir) if rendered else None
    glb = export_glb(args.output_dir)
    write_report(args.output_dir, spec, glb)
    summary = {
        "status": "loop_tower_sketch_rag_papercraft_generated_needs_physical_validation",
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
