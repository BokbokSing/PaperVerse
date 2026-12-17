#!/usr/bin/env python3
"""Build a sketch-driven, RAG-guided papercraft pack for the corner building."""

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
from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SKETCH = ROOT / "outputs" / "corner_building_sketch_v1" / "sketch_manifest.json"
DEFAULT_KB = ROOT / "outputs" / "papercraft_rag_kb_v1"
DEFAULT_OUTPUT = ROOT / "outputs" / "corner_building_sketch_rag_papercraft_v1"

PAGE = (2480, 3508)
MARGIN = 110
INK = (38, 43, 51, 255)
MUTED = (105, 113, 126, 255)
LIGHT = (239, 243, 248, 255)
CUT = (40, 45, 54, 255)
FOLD = (96, 112, 132, 220)
TAB = (255, 247, 229, 255)
RED = (218, 44, 56, 255)
BLUE = (37, 96, 184, 255)
GREEN = (35, 122, 96, 255)
BRICK = (164, 83, 49, 255)
CONCRETE = (248, 248, 244, 255)
GLASS = (225, 246, 238, 255)
SHOP = (255, 251, 236, 255)
PAPER = (255, 255, 255, 255)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size, index=1 if bold and candidate.endswith(".ttc") else 0)
            except OSError:
                continue
    return ImageFont.load_default()


FONT_H1 = font(46, True)
FONT_H2 = font(30, True)
FONT_BODY = font(22)
FONT_SMALL = font(17)
FONT_TINY = font(14)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def draw_header(draw: ImageDraw.ImageDraw, title: str, page_no: int, subtitle: str = "") -> None:
    draw.text((MARGIN, 54), "Sketch + RAG Papercraft", font=FONT_SMALL, fill=RED)
    draw.text((MARGIN, 82), title, font=FONT_H1, fill=INK)
    if subtitle:
        draw.text((MARGIN, 132), subtitle, font=FONT_BODY, fill=MUTED)
    draw.text((PAGE[0] - MARGIN - 48, 64), f"{page_no:02d}", font=FONT_H2, fill=RED)
    draw.line((MARGIN, 172, PAGE[0] - MARGIN, 172), fill=(220, 226, 235, 255), width=3)


def dashed(draw: ImageDraw.ImageDraw, p0: tuple[int, int], p1: tuple[int, int], fill=FOLD, width: int = 3, dash: int = 16, gap: int = 10) -> None:
    x0, y0 = p0
    x1, y1 = p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length == 0:
        return
    vx = (x1 - x0) / length
    vy = (y1 - y0) / length
    d = 0.0
    while d < length:
        end = min(length, d + dash)
        draw.line((x0 + vx * d, y0 + vy * d, x0 + vx * end, y0 + vy * end), fill=fill, width=width)
        d += dash + gap


def marker(draw: ImageDraw.ImageDraw, x: int, y: int, label: str, fill=RED) -> None:
    r = 20
    draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=None)
    tw = draw.textlength(label, font=FONT_TINY)
    draw.text((x - tw / 2, y - 8), label, font=FONT_TINY, fill=PAPER)


class GlueNumbers:
    def __init__(self) -> None:
        self.value = 1

    def next(self) -> str:
        out = f"{self.value}"
        self.value += 1
        return out


def part_label(draw: ImageDraw.ImageDraw, x: int, y: int, code: str, name: str, color=RED) -> None:
    text = f"{code} {name}"
    bbox = draw.textbbox((0, 0), text, font=FONT_SMALL)
    draw.rounded_rectangle((x, y, x + bbox[2] - bbox[0] + 24, y + 30), radius=12, fill=color)
    draw.text((x + 12, y + 6), text, font=FONT_SMALL, fill=PAPER)


def add_tab(draw: ImageDraw.ImageDraw, edge: str, rect: tuple[int, int, int, int], glue: GlueNumbers, length: int = 54) -> None:
    x0, y0, x1, y1 = rect
    label = glue.next()
    if edge == "left":
        poly = [(x0, y0 + 18), (x0 - length, y0 + 44), (x0 - length, y1 - 44), (x0, y1 - 18)]
        cx, cy = x0 - length // 2, (y0 + y1) // 2
    elif edge == "right":
        poly = [(x1, y0 + 18), (x1 + length, y0 + 44), (x1 + length, y1 - 44), (x1, y1 - 18)]
        cx, cy = x1 + length // 2, (y0 + y1) // 2
    elif edge == "top":
        poly = [(x0 + 18, y0), (x0 + 44, y0 - length), (x1 - 44, y0 - length), (x1 - 18, y0)]
        cx, cy = (x0 + x1) // 2, y0 - length // 2
    else:
        poly = [(x0 + 18, y1), (x0 + 44, y1 + length), (x1 - 44, y1 + length), (x1 - 18, y1)]
        cx, cy = (x0 + x1) // 2, y1 + length // 2
    draw.polygon(poly, fill=TAB, outline=CUT)
    dashed(draw, poly[0], poly[-1], fill=FOLD, width=2)
    marker(draw, cx, cy, label)


def rect(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int], fill, outline=CUT, width: int = 4) -> None:
    draw.rectangle(r, fill=fill, outline=outline, width=width)


def draw_glass_grid(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int], cols: int, rows: int) -> None:
    rect(draw, r, GLASS, GREEN, 4)
    x0, y0, x1, y1 = r
    for i in range(1, cols):
        x = x0 + (x1 - x0) * i // cols
        draw.line((x, y0, x, y1), fill=GREEN, width=2)
    for j in range(1, rows):
        y = y0 + (y1 - y0) * j // rows
        draw.line((x0, y, x1, y), fill=GREEN, width=2)
    colors = [(56, 128, 90, 120), (42, 108, 136, 120), (92, 144, 66, 110), (26, 90, 78, 100)]
    for i in range(cols):
        if i % 2 == 0:
            x = x0 + (x1 - x0) * i // cols
            nx = x0 + (x1 - x0) * (i + 1) // cols
            draw.rectangle((x + 2, y0 + 2, nx - 2, y1 - 2), fill=colors[i % len(colors)])


def draw_bricks(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int]) -> None:
    rect(draw, r, (248, 224, 211, 255), BRICK, 4)
    x0, y0, x1, y1 = r
    for y in range(y0 + 20, y1, 28):
        draw.line((x0, y, x1, y), fill=(184, 104, 72, 210), width=2)
        offset = 30 if ((y - y0) // 28) % 2 else 0
        for x in range(x0 - offset, x1, 58):
            draw.line((x, y - 28, x, y), fill=(184, 104, 72, 200), width=2)


def draw_storefront(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int]) -> None:
    rect(draw, r, SHOP, CUT, 4)
    x0, y0, x1, y1 = r
    sign_h = 70
    rect(draw, (x0, y0, x1, y0 + sign_h), (255, 245, 205, 255), CUT, 3)
    draw.text((x0 + 36, y0 + 22), "SHOP SIGN", font=FONT_SMALL, fill=INK)
    draw.text((x0 + (x1 - x0) // 2 - 60, y0 + 22), "CORNER ENTRY", font=FONT_SMALL, fill=INK)
    for x in [x0 + 135, x0 + 300, x0 + 470]:
        draw.rectangle((x, y0 + sign_h, x + 18, y1), fill=(224, 207, 190, 255), outline=CUT, width=2)
    draw_glass_grid(draw, (x0 + 38, y0 + 120, x0 + 220, y1 - 42), 3, 2)
    rect(draw, (x0 + 285, y0 + 105, x0 + 385, y1 - 25), (251, 251, 246, 255), CUT, 3)
    draw.line((x0 + 335, y0 + 105, x0 + 335, y1 - 25), fill=MUTED, width=2)
    draw_glass_grid(draw, (x0 + 460, y0 + 120, x1 - 38, y1 - 42), 3, 2)


def draw_box_net(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    d: int,
    code: str,
    name: str,
    fill,
    glue: GlueNumbers,
    detail: str = "",
) -> None:
    front = (x + d, y + d, x + d + w, y + d + h)
    left = (x, y + d, x + d, y + d + h)
    right = (x + d + w, y + d, x + d + w + d, y + d + h)
    back = (x + d + w + d, y + d, x + d + w + d + w, y + d + h)
    top = (x + d, y, x + d + w, y + d)
    bottom = (x + d, y + d + h, x + d + w, y + d + h + d)
    for panel in [left, front, right, back, top, bottom]:
        rect(draw, panel, fill, CUT, 4)
    for p0, p1 in [
        ((x + d, y + d), (x + d, y + d + h)),
        ((x + d + w, y + d), (x + d + w, y + d + h)),
        ((x + d + w + d, y + d), (x + d + w + d, y + d + h)),
        ((x + d, y + d), (x + d + w, y + d)),
        ((x + d, y + d + h), (x + d + w, y + d + h)),
    ]:
        dashed(draw, p0, p1, width=3)
    for edge_rect, edge in [(left, "left"), (back, "right"), (top, "top"), (bottom, "bottom")]:
        add_tab(draw, edge, edge_rect, glue)
    part_label(draw, front[0] + 12, front[1] + 12, code, name, RED if code.startswith("A") else BLUE)
    if detail == "ground":
        draw_storefront(draw, (front[0] + 30, front[1] + 40, front[2] - 30, front[3] - 35))
        for panel in [left, right, back]:
            draw_bricks(draw, (panel[0] + 16, panel[1] + 55, panel[2] - 16, panel[3] - 35))
    elif detail == "upper":
        for i in range(3):
            wx = front[0] + 110 + i * 155
            rect(draw, (wx, front[1] + 98, wx + 65, front[1] + 205), (250, 251, 248, 255), CUT, 3)
        for panel in [left, right, back]:
            rect(draw, (panel[0] + 24, panel[1] + 120, panel[2] - 24, panel[1] + 210), (250, 251, 248, 255), MUTED, 2)


def draw_tray_net(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, d: int, lip: int, code: str, name: str, glue: GlueNumbers, fill=CONCRETE) -> None:
    center = (x + lip, y + lip, x + lip + w, y + lip + d)
    rect(draw, center, fill, CUT, 4)
    flaps = {
        "top": (x + lip, y, x + lip + w, y + lip),
        "bottom": (x + lip, y + lip + d, x + lip + w, y + lip + d + lip),
        "left": (x, y + lip, x + lip, y + lip + d),
        "right": (x + lip + w, y + lip, x + lip + w + lip, y + lip + d),
    }
    for edge, r in flaps.items():
        rect(draw, r, fill, CUT, 4)
        if edge in ("top", "bottom"):
            dashed(draw, (r[0], r[3] if edge == "top" else r[1]), (r[2], r[3] if edge == "top" else r[1]))
        else:
            dashed(draw, (r[2] if edge == "left" else r[0], r[1]), (r[2] if edge == "left" else r[0], r[3]))
        add_tab(draw, edge, r, glue, length=42)
    part_label(draw, center[0] + 12, center[1] + 12, code, name, BLUE if code.startswith("B") else RED)
    for i in range(1, 8):
        xx = center[0] + i * w // 8
        draw.line((xx - 18, center[1] + 20, xx + 18, center[3] - 20), fill=(155, 164, 174, 200), width=2)


def draw_wrap_strip(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, code: str, name: str, glue: GlueNumbers, mode: str) -> None:
    r = (x, y, x + w, y + h)
    if mode == "glass":
        draw_glass_grid(draw, r, 14, 3)
    elif mode == "brick":
        draw_bricks(draw, r)
    else:
        rect(draw, r, SHOP, CUT, 4)
    for frac in [0.18, 0.50, 0.82]:
        xx = x + int(w * frac)
        dashed(draw, (xx, y), (xx, y + h), width=3)
        marker(draw, xx, y - 24, glue.next(), BLUE)
    add_tab(draw, "left", r, glue, length=48)
    add_tab(draw, "right", r, glue, length=48)
    part_label(draw, x + 12, y + 12, code, name, BLUE)


def draw_flat_part(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int], code: str, name: str, glue: GlueNumbers, fill, outline=BLUE, tabs=True) -> None:
    rect(draw, r, fill, outline, 4)
    if tabs:
        add_tab(draw, "left", r, glue, length=38)
        add_tab(draw, "right", r, glue, length=38)
    part_label(draw, r[0] + 10, r[1] + 10, code, name, BLUE if not code.startswith("S") else RED)


def draw_legend(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    draw.text((x, y), "Legend", font=FONT_H2, fill=INK)
    y += 50
    draw.line((x, y, x + 92, y), fill=CUT, width=5)
    draw.text((x + 118, y - 14), "cut / outside edge", font=FONT_BODY, fill=INK)
    y += 48
    dashed(draw, (x, y), (x + 92, y), fill=FOLD, width=4)
    draw.text((x + 118, y - 14), "fold line", font=FONT_BODY, fill=INK)
    y += 48
    draw.polygon([(x, y), (x + 90, y - 24), (x + 90, y + 24)], fill=TAB, outline=CUT)
    marker(draw, x + 116, y, "1")
    draw.text((x + 150, y - 14), "glue tab and matching number", font=FONT_BODY, fill=INK)


def build_query_packet(sketch: dict[str, Any], output_dir: Path) -> Path:
    parts = sketch["parts"]
    query = {
        "object_type": "urban_corner_shop_building",
        "image_part_segmentation": {
            "source": "structural_sketch",
            "parts": parts,
            "semantic_groups": {
                "structure": ["A1 roof cap", "A2 upper white block", "A3 ground shop shell"],
                "local_depth": ["B1 upper balcony slab", "B2 middle balcony slab", "D3 side AC box", "E2 side pipe/scaffold"],
                "applique": ["C1 green window grid", "C2 brick belt", "D1 vertical signboard", "D2 shop sign strip", "E1 balcony railings"],
            },
        },
        "mesh_analysis": {
            "source": "sketch_structural_proxy_before_mesh",
            "quality": "clean_abstracted_massing",
            "mass_graph": [
                {"id": "ground_shop_shell", "type": "flat_modern_block wall_shell shopfront", "height_ratio": 0.25, "depth_ratio": 0.55},
                {"id": "green_glass_band", "type": "dense_facade_applique window_applique_grid wrap_band", "height_ratio": 0.16},
                {"id": "middle_balcony", "type": "balcony local_component shallow_tray", "projection": "front_and_side"},
                {"id": "upper_white_block", "type": "flat_modern_block wall_shell", "height_ratio": 0.28},
                {"id": "roof_cap", "type": "roof_cap_with_tabs flat_roof overhang", "height_ratio": 0.05},
                {"id": "vertical_signboard", "type": "signage facade_strip applique", "attachment": "left_front_edge"},
            ],
            "failure_modes": ["single_photo_hidden_side_estimation", "curved_corner_approximated_by_faceted_wrap"],
        },
        "style_features": {
            "archetype": "scene_diorama",
            "roof_type": ["flat_roof", "roof_cap_with_tabs"],
            "facade_detail_density": "high",
            "needs_internal_support": True,
            "preferred_templates": [
                "display_base",
                "alignment_slot",
                "facade_texture_panel",
                "window_applique_grid",
                "door_applique",
                "repeated_window_appliques",
                "internal_roof_rib",
                "rectangular_box_shell",
                "simple_roof_or_cap",
                "roof_cap_with_tabs",
            ],
        },
    }
    path = output_dir / "rag_query_from_sketch.json"
    path.write_text(json.dumps(query, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def run_rag(query_path: Path, kb_dir: Path, output_dir: Path) -> dict[str, Any]:
    raw_path = output_dir / "rag_result_raw.json"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "query_papercraft_rag_kb.py"),
        "--query",
        str(query_path),
        "--kb-dir",
        str(kb_dir),
        "--top-k",
        "60",
        "--output",
        str(raw_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    raw["retrieved_cases"] = rerank_cases(raw.get("retrieved_cases", []))
    raw["rerank_note"] = (
        "Urban corner building rerank: prioritize scene diorama, flat block, display base, "
        "Tokyo/Building references; use cathedral references only for tab numbering/applique density."
    )
    reranked_path = output_dir / "rag_result_reranked.json"
    reranked_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return raw


def rerank_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for case in cases:
        title = str(case.get("title", "")).lower()
        classification = str(case.get("classification", ""))
        tags = set(case.get("structure_tags", []) or [])
        templates = set(case.get("template_candidates", []) or [])
        score = float(case.get("score", 0.0))
        bonus = 0.0
        if classification == "scene_diorama":
            bonus += 0.65
        if "building" in title or "station" in title or "government" in title or "town" in title:
            bonus += 0.38
        if {"flat_modern_block", "dense_facade_applique"} <= tags:
            bonus += 0.24
        if {"display_base", "alignment_slot"} & templates:
            bonus += 0.20
        if {"facade_texture_panel", "window_applique_grid"} <= templates:
            bonus += 0.16
        if "religious_building" in classification:
            bonus -= 0.35
        if "spire" in tags or "dome" in tags:
            bonus -= 0.24
        case = dict(case)
        case["base_score"] = case.get("score", 0.0)
        case["rerank_bonus"] = round(bonus, 4)
        case["score"] = round(score + bonus, 4)
        out.append(case)
    return sorted(out, key=lambda item: item["score"], reverse=True)


def design_spec(rag: dict[str, Any]) -> dict[str, Any]:
    refs = rag.get("retrieved_cases", [])[:5]
    return {
        "version": "sketch_rag_v1",
        "principle": "Main shells define volume; facade identity is separate appliques and local thin parts.",
        "rag_references": [
            {
                "contents_id": c.get("contents_id"),
                "title": c.get("title"),
                "score": c.get("score"),
                "reuse": c.get("reuse_suggestion", []),
                "learned_patterns": (c.get("official_part_graph_candidate_summary") or {}).get("learned_patterns", []),
            }
            for c in refs
        ],
        "parts": [
            {"code": "A1", "name": "roof cap shallow tray", "layer": "L1_main_structure", "build_role": "caps upper white block"},
            {"code": "A2", "name": "upper white block box shell", "layer": "L1_main_structure", "build_role": "main upper volume"},
            {"code": "A3", "name": "ground shop box shell", "layer": "L1_main_structure", "build_role": "load-bearing base volume"},
            {"code": "B1", "name": "upper balcony tray", "layer": "L3_local_components", "build_role": "thin protruding slab"},
            {"code": "B2", "name": "middle balcony tray", "layer": "L3_local_components", "build_role": "thin protruding slab"},
            {"code": "C1", "name": "green glass wrap applique", "layer": "L4_visual_appliques", "build_role": "facade identity band"},
            {"code": "C2", "name": "brick belt wrap", "layer": "L4_visual_appliques", "build_role": "facade identity band"},
            {"code": "D1", "name": "vertical signboard thin box", "layer": "L3_local_components", "build_role": "left facade sign"},
            {"code": "D2", "name": "shop sign strip", "layer": "L4_visual_appliques", "build_role": "front ground signage"},
            {"code": "D3", "name": "side AC mini box", "layer": "L3_local_components", "build_role": "small side protrusion"},
            {"code": "E1", "name": "balcony railing strips", "layer": "L4_visual_appliques", "build_role": "thin line details"},
            {"code": "E2", "name": "side pipe/scaffold strips", "layer": "L4_visual_appliques", "build_role": "thin side details"},
            {"code": "S1", "name": "display base with footprint", "layer": "L2_connection_system", "build_role": "alignment and support"},
            {"code": "S2", "name": "vertical internal rib", "layer": "L2_connection_system", "build_role": "prevents shell collapse"},
            {"code": "S3", "name": "balcony underside braces", "layer": "L2_connection_system", "build_role": "supports slab cantilever"},
        ],
        "assembly_order": [
            "Cut all pieces and pre-score dashed fold lines.",
            "Build A3 ground shop shell and glue it to S1 footprint.",
            "Wrap C2 brick belt and C1 glass band around the shell as separate bands.",
            "Build A2 upper block, insert S2 rib, then attach above glass band.",
            "Fold B1/B2 shallow trays and glue to marked balcony seams.",
            "Attach A1 roof cap, then D1 signboard, D3 AC box, E1 railings and E2 side pipes.",
            "Use front/side/top planning sketches to check silhouette before final glue sets.",
        ],
        "official_style_rules_applied": [
            "Numbered glue markers on tabs and matching seams.",
            "Separate applique sheets for facade details instead of raw photo texture.",
            "Internal support ribs for tall stacked block.",
            "Display base with footprint/alignment slots.",
            "Instruction pages separate subassemblies, not just a final net.",
        ],
    }


def make_print_pages(spec: dict[str, Any], sketch_dir: Path, output_dir: Path) -> list[Path]:
    glue = GlueNumbers()
    pages: list[Image.Image] = []

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 1 - Main Structural Shells", 1, "A-parts are volume-bearing boxes; details are kept off the shell.")
    draw_box_net(d, 130, 330, 610, 390, 170, "A2", "upper block shell", CONCRETE, glue, detail="upper")
    draw_box_net(d, 130, 1280, 720, 480, 210, "A3", "ground shop shell", SHOP, glue, detail="ground")
    draw_tray_net(d, 1450, 390, 690, 330, 72, "A1", "roof cap tray", glue, fill=(250, 250, 246, 255))
    draw_legend(d, 1490, 1000)
    d.text((1490, 1280), "RAG rule: shell first, details later.", font=FONT_H2, fill=INK)
    for i, text in enumerate(["Use large box shells for stability.", "Do not wrap the whole photo onto A2/A3.", "Facade bands C1/C2 attach after shells are square."]):
        d.text((1490, 1345 + i * 44), f"- {text}", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 2 - Balcony Trays and Facade Wraps", 2, "Thin trays create depth; glass/brick are separate wrap bands.")
    draw_tray_net(d, 150, 330, 820, 170, 74, "B1", "upper balcony tray", glue)
    draw_tray_net(d, 150, 820, 960, 190, 78, "B2", "middle balcony tray", glue)
    draw_wrap_strip(d, 150, 1400, 1840, 235, "C1", "green glass band wrap", glue, "glass")
    draw_wrap_strip(d, 150, 1780, 1840, 190, "C2", "brick belt wrap", glue, "brick")
    for i, y in enumerate([2190, 2285, 2380], start=1):
        draw_flat_part(d, (150, y, 1300, y + 48), f"S3-{i}", "balcony underside brace", glue, (245, 247, 250, 255), outline=MUTED, tabs=False)
        dashed(d, (270, y + 24), (1180, y + 24), width=2)
    d.text((150, 2590), "Placement note: C1 and C2 are applique wraps. Align their vertical dashed seams to the front corner and side edge.", font=FONT_BODY, fill=INK)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 3 - Local Details and Appliques", 3, "Small pieces carry identity: signboard, railings, AC, shop signs and windows.")
    draw_flat_part(d, (160, 360, 380, 980), "D1", "vertical signboard", glue, (220, 236, 247, 255), outline=BLUE)
    for i, word in enumerate(["MEI", "DU", "CAFE", "ROOM"]):
        d.text((220, 430 + i * 125), word, font=FONT_H2, fill=BLUE)
    draw_flat_part(d, (500, 360, 1480, 470), "D2", "shop sign strip", glue, (255, 245, 205, 255), outline=BLUE)
    d.text((565, 394), "SHOP SIGN     CORNER ENTRANCE     SHOP SIGN", font=FONT_BODY, fill=INK)
    draw_box_net(d, 1530, 300, 170, 120, 52, "D3", "side AC box", (250, 250, 247, 255), glue)
    for y in range(380, 460, 18):
        d.line((1598, y, 1708, y), fill=MUTED, width=2)
    for i, y in enumerate([1120, 1220, 1320], start=1):
        draw_flat_part(d, (160, y, 1660, y + 45), f"E1-{i}", "balcony railing strip", glue, (245, 249, 250, 255), outline=MUTED, tabs=False)
        for x in range(210, 1600, 95):
            d.line((x, y, x, y + 45), fill=MUTED, width=2)
    for i, x in enumerate([160, 265, 370, 475], start=1):
        draw_flat_part(d, (x, 1520, x + 45, 2050), f"E2-{i}", "pipe/scaffold strip", glue, (245, 247, 250, 255), outline=MUTED, tabs=False)
    for row in range(2):
        for col in range(5):
            x = 650 + col * 170
            y = 1530 + row * 190
            draw_flat_part(d, (x, y, x + 115, y + 130), f"W{row+1}-{col+1}", "window applique", glue, GLASS, outline=GREEN, tabs=False)
            d.line((x + 58, y, x + 58, y + 130), fill=GREEN, width=2)
            d.line((x, y + 65, x + 115, y + 65), fill=GREEN, width=2)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 4 - Base, Ribs and Alignment", 4, "Support pieces turn the sketch into a buildable physical model.")
    base = (220, 360, 1780, 1780)
    rect(d, base, (235, 229, 212, 255), CUT, 5)
    d.text((250, 390), "S1 display base / footprint", font=FONT_H2, fill=INK)
    # Footprints.
    for r, color, label in [
        ((650, 1080, 1340, 1540), RED, "A3 ground shell"),
        ((650, 810, 1340, 1080), GREEN, "C1/C2 wrap bands"),
        ((720, 555, 1270, 810), BLUE, "A2 upper block"),
    ]:
        d.rectangle(r, outline=color, width=4)
        d.text((r[0] + 16, r[1] + 16), label, font=FONT_SMALL, fill=color)
    for x in range(base[0] + 120, base[2] - 80, 180):
        dashed(d, (x, base[1] + 80), (x, base[3] - 80), fill=(255, 255, 255, 190), width=2)
    for y in range(base[1] + 120, base[3] - 80, 180):
        dashed(d, (base[0] + 80, y), (base[2] - 80, y), fill=(255, 255, 255, 190), width=2)
    for i, y in enumerate([1930, 2150, 2370], start=1):
        draw_flat_part(d, (230, y, 1180, y + 120), f"S2-{i}", "vertical internal rib", glue, (245, 247, 250, 255), outline=MUTED, tabs=True)
        dashed(d, (350, y + 60), (1060, y + 60), width=2)
        d.rectangle((625, y + 20, 785, y + 100), outline=RED, width=3)
    d.text((1320, 1950), "Internal rib rule from RAG:", font=FONT_H2, fill=INK)
    for i, text in enumerate(["Use at least 3 ribs inside stacked shells.", "Slots/footprint marks prevent twisted floors.", "Add braces under balcony trays before final facade appliques."]):
        d.text((1320, 2015 + i * 46), f"- {text}", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    out_paths: list[Path] = []
    for i, page in enumerate(pages, start=1):
        path = output_dir / f"print_sheet_{i:02d}.png"
        page.convert("RGB").save(path, quality=95)
        out_paths.append(path)
    make_pdf(out_paths, output_dir / "printable_net_sketch_rag.pdf")
    return out_paths


def make_instruction_pages(spec: dict[str, Any], sketch_dir: Path, output_dir: Path) -> list[Path]:
    pages: list[Image.Image] = []
    structural = Image.open(sketch_dir / "corner_building_structural_sketch.png").convert("RGB")
    numbered = Image.open(sketch_dir / "corner_building_numbered_parts_sketch.png").convert("RGB")
    three = Image.open(sketch_dir / "corner_building_three_view_planning_sketch.png").convert("RGB")
    preview = Image.open(output_dir / "assembled_proxy_preview.png").convert("RGB")

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 1 - Design Basis", 5, "The fold plan is driven by the clean sketch, then refined by PDF-RAG rules.")
    paste_fit(p, structural, (140, 250, 950, 1500))
    paste_fit(p, preview, (1120, 270, 2250, 1180))
    d.text((1120, 1230), "Why this is better than direct photo texture:", font=FONT_H2, fill=INK)
    for i, text in enumerate(spec["official_style_rules_applied"]):
        d.text((1120, 1290 + i * 46), f"- {text}", font=FONT_BODY, fill=MUTED)
    d.text((140, 1590), "Layer split", font=FONT_H2, fill=INK)
    layer_lines = [
        "L1 structure: A1 roof cap, A2 upper block, A3 shop shell.",
        "L2 supports: S1 base, S2 ribs, S3 balcony braces.",
        "L3 local geometry: B1/B2 trays, D1 sign, D3 AC box.",
        "L4 appliques: C1 glass, C2 brick, D2 signs, E1/E2 thin details.",
    ]
    for i, text in enumerate(layer_lines):
        d.text((140, 1650 + i * 45), f"- {text}", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 2 - RAG References Used", 6, "Retrieved official PDFs guide decomposition, tab style, base alignment and instruction layout.")
    y = 250
    for i, ref in enumerate(spec["rag_references"][:5], start=1):
        box = (150, y, 2320, y + 330)
        d.rounded_rectangle(box, radius=18, outline=(215, 223, 235, 255), width=3, fill=(250, 252, 255, 255))
        marker(d, box[0] + 35, box[1] + 42, str(i))
        d.text((box[0] + 78, box[1] + 24), f"{ref['contents_id']} - {ref['title']}", font=FONT_H2, fill=INK)
        d.text((box[0] + 78, box[1] + 72), f"reranked score: {ref['score']}", font=FONT_BODY, fill=MUTED)
        d.text((box[0] + 78, box[1] + 116), "Reuse: " + ", ".join(ref.get("reuse", [])[:7]), font=FONT_BODY, fill=INK)
        patterns = ", ".join(ref.get("learned_patterns", [])[:4]) or "case-level style / visual layout"
        d.text((box[0] + 78, box[1] + 162), "Patterns: " + patterns, font=FONT_BODY, fill=MUTED)
        y += 375
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 3 - Assembly Sequence", 7, "Build structural subassemblies first; attach facade pieces after squareness is checked.")
    steps = spec["assembly_order"]
    y = 270
    for i, step in enumerate(steps, start=1):
        marker(d, 170, y + 22, str(i))
        d.text((220, y), step, font=FONT_BODY, fill=INK)
        y += 105
    paste_fit(p, numbered, (260, 1110, 1190, 2500))
    paste_fit(p, three, (1260, 1120, 2320, 1920))
    d.text((1260, 2010), "Validation before final glue:", font=FONT_H2, fill=INK)
    checks = [
        "Front glass band sits above brick belt, not printed on the shell.",
        "Balcony trays protrude beyond the wall in front and side views.",
        "Vertical sign hangs from the left facade edge.",
        "Base footprint keeps A3 and A2 centered and square.",
    ]
    for i, text in enumerate(checks):
        d.text((1260, 2075 + i * 44), f"- {text}", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 4 - Part Inventory", 8, "Part types are grouped by structural role, following the KB layer taxonomy.")
    groups: dict[str, list[dict[str, Any]]] = {}
    for part in spec["parts"]:
        groups.setdefault(part["layer"], []).append(part)
    y = 260
    for layer, parts in groups.items():
        d.text((150, y), layer, font=FONT_H2, fill=RED)
        y += 48
        for part in parts:
            d.text((175, y), f"{part['code']}  {part['name']} - {part['build_role']}", font=FONT_BODY, fill=INK)
            y += 38
        y += 30
    d.text((150, 2840), "Caveat", font=FONT_H2, fill=INK)
    d.text((150, 2895), "This is a software-side official-style pack. Hidden side/back proportions are estimated from the sketch and still require physical print-cut-glue validation.", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    out_paths = []
    for i, page in enumerate(pages, start=1):
        path = output_dir / f"instruction_page_{i:02d}.png"
        page.convert("RGB").save(path, quality=95)
        out_paths.append(path)
    make_pdf(out_paths, output_dir / "assembly_instructions_sketch_rag.pdf")
    return out_paths


def paste_fit(canvas: Image.Image, image: Image.Image, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    fitted = ImageOps.contain(image.convert("RGB"), (x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
    px = x0 + (x1 - x0 - fitted.width) // 2
    py = y0 + (y1 - y0 - fitted.height) // 2
    canvas.paste(fitted, (px, py))
    ImageDraw.Draw(canvas).rectangle(box, outline=(215, 223, 235, 255), width=3)


def make_proxy_preview(output_dir: Path) -> Path:
    img = Image.new("RGBA", (1500, 1250), (246, 248, 251, 255))
    d = ImageDraw.Draw(img)
    d.text((55, 35), "Assembled proxy from sketch-RAG parts", font=FONT_H1, fill=INK)
    # Isometric-like stacked slabs.
    def face(poly, fill, outline=CUT):
        d.polygon(poly, fill=fill, outline=outline)
        d.line(poly + [poly[0]], fill=outline, width=4)

    face([(500, 850), (1000, 850), (1115, 775), (615, 775)], SHOP)
    face([(500, 850), (1000, 850), (1000, 1060), (500, 1060)], SHOP)
    face([(1000, 850), (1115, 775), (1115, 970), (1000, 1060)], (238, 232, 222, 255))
    face([(455, 720), (1060, 720), (1170, 655), (565, 655)], (248, 224, 211, 255), BRICK)
    face([(455, 720), (1060, 720), (1060, 815), (455, 815)], (248, 224, 211, 255), BRICK)
    face([(470, 565), (1045, 565), (1140, 510), (565, 510)], GLASS, GREEN)
    face([(470, 565), (1045, 565), (1045, 710), (470, 710)], GLASS, GREEN)
    draw_glass_grid(d, (500, 585, 1010, 690), 10, 3)
    face([(400, 480), (1110, 480), (1210, 430), (500, 430)], CONCRETE)
    face([(520, 260), (970, 260), (1040, 220), (590, 220)], CONCRETE)
    face([(520, 260), (970, 260), (970, 450), (520, 450)], CONCRETE)
    face([(470, 190), (1010, 155), (1090, 210), (535, 250)], (250, 250, 246, 255))
    face([(360, 540), (455, 505), (455, 800), (360, 845)], (220, 236, 247, 255), BLUE)
    for i, text in enumerate(["MEI", "DU", "CAFE"]):
        d.text((382, 580 + i * 75), text, font=FONT_SMALL, fill=BLUE)
    d.text((55, 1040), "Model idea: structural boxes + trays + wrap bands + thin appliques, not one wrapped photograph.", font=FONT_BODY, fill=MUTED)
    path = output_dir / "assembled_proxy_preview.png"
    img.convert("RGB").save(path, quality=95)
    return path


def make_contact_sheet(output_dir: Path, sketch_dir: Path) -> Path:
    sheet = Image.new("RGB", (2400, 1600), (246, 248, 251))
    d = ImageDraw.Draw(sheet)
    d.text((60, 40), "Sketch-driven RAG papercraft pack", font=FONT_H1, fill=INK)
    items = [
        ("structural sketch", sketch_dir / "corner_building_structural_sketch.png"),
        ("three-view planning", sketch_dir / "corner_building_three_view_planning_sketch.png"),
        ("assembled proxy", output_dir / "assembled_proxy_preview.png"),
        ("print sheet 1", output_dir / "print_sheet_01.png"),
        ("print sheet 2", output_dir / "print_sheet_02.png"),
        ("instructions", output_dir / "instruction_page_03.png"),
    ]
    positions = [(70, 145), (840, 145), (1610, 145), (70, 855), (840, 855), (1610, 855)]
    for (label, path), pos in zip(items, positions):
        img = Image.open(path).convert("RGB")
        fitted = ImageOps.contain(img, (690, 610), Image.Resampling.LANCZOS)
        sheet.paste(fitted, pos)
        d.text((pos[0], pos[1] + 625), label, font=FONT_BODY, fill=INK)
    out = output_dir / "sketch_rag_overview_contact_sheet.png"
    sheet.save(out, quality=95)
    return out


def make_pdf(image_paths: list[Path], pdf_path: Path) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(pdf_path), pagesize=A4)
    page_w, page_h = A4
    for path in image_paths:
        c.drawImage(str(path), 0, 0, width=page_w, height=page_h, preserveAspectRatio=True, anchor="c")
        c.showPage()
    c.save()


def render_pdf(pdf_path: Path, output_dir: Path, max_pages: int = 8) -> list[Path]:
    ensure_dir(output_dir)
    bundled = Path.home() / ".cache" / "codex-runtimes" / "codex-primary-runtime" / "dependencies" / "bin" / "override" / "pdftoppm"
    pdftoppm = shutil.which("pdftoppm") or str(bundled)
    if not Path(pdftoppm).exists():
        return []
    prefix = output_dir / pdf_path.stem
    subprocess.run(
        [pdftoppm, "-png", "-f", "1", "-l", str(max_pages), "-scale-to", "1100", str(pdf_path), str(prefix)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return sorted(output_dir.glob(f"{pdf_path.stem}-*.png"))


def make_pdf_qa_contact(rendered: list[Path], output_dir: Path) -> Path:
    thumbs = []
    for path in rendered:
        img = Image.open(path).convert("RGB")
        thumbs.append((path.name, ImageOps.contain(img, (500, 710), Image.Resampling.LANCZOS)))
    cols = 4
    rows = max(1, math.ceil(len(thumbs) / cols))
    sheet = Image.new("RGB", (cols * 560 + 80, rows * 790 + 120), (246, 248, 251))
    d = ImageDraw.Draw(sheet)
    d.text((40, 30), "Rendered PDF QA", font=FONT_H1, fill=INK)
    for idx, (name, img) in enumerate(thumbs):
        x = 40 + (idx % cols) * 560
        y = 110 + (idx // cols) * 790
        sheet.paste(img, (x, y))
        d.text((x, y + img.height + 12), name, font=FONT_SMALL, fill=MUTED)
    out = output_dir / "rendered_pdf_qa_contact_sheet.png"
    sheet.save(out, quality=95)
    return out


def export_proxy_glb(output_dir: Path) -> Path | None:
    try:
        import trimesh
    except Exception:
        return None

    scene = trimesh.Scene()
    parts = [
        ("ground", (4.8, 2.7, 1.6), (0, 0, 0.8), (248, 235, 218, 255)),
        ("brick", (5.2, 2.9, 0.55), (0, 0, 1.9), (188, 102, 68, 255)),
        ("glass", (5.0, 2.8, 0.85), (0, 0, 2.6), (64, 145, 116, 255)),
        ("upper", (3.7, 2.2, 1.65), (0, 0, 3.85), (245, 245, 240, 255)),
        ("roof", (4.6, 2.8, 0.18), (0, 0, 4.78), (230, 230, 225, 255)),
        ("balcony1", (5.5, 3.1, 0.18), (0, -0.2, 3.25), (238, 238, 232, 255)),
        ("balcony2", (5.8, 3.2, 0.18), (0, -0.2, 2.95), (238, 238, 232, 255)),
        ("sign", (0.16, 0.08, 1.85), (-2.7, -1.45, 2.7), (80, 150, 210, 255)),
        ("ac", (0.45, 0.22, 0.32), (2.65, -1.43, 2.85), (245, 245, 240, 255)),
    ]
    for name, extents, center, color in parts:
        mesh = trimesh.creation.box(extents=extents)
        mesh.apply_translation(center)
        mesh.visual.vertex_colors = color
        scene.add_geometry(mesh, node_name=name)
    out = output_dir / "sketch_rag_proxy.glb"
    scene.export(out)
    return out


def write_report(output_dir: Path, spec: dict[str, Any], rag: dict[str, Any], glb_path: Path | None) -> None:
    lines = [
        "# Sketch-driven RAG papercraft report",
        "",
        "## What changed",
        "",
        "- The input is now the cleaned structural sketch, not the raw photo.",
        "- The generator separates structural shells, local 3D pieces, visual appliques and support/alignment pieces.",
        "- RAG is reranked for urban scene/building cases; cathedral cases are only style evidence for glue markers and dense appliques.",
        "",
        "## Top RAG references",
        "",
    ]
    for ref in spec["rag_references"][:5]:
        lines.append(f"- {ref['contents_id']} - {ref['title']} (score {ref['score']})")
    lines += [
        "",
        "## Outputs",
        "",
        "- printable_net_sketch_rag.pdf",
        "- assembly_instructions_sketch_rag.pdf",
        "- sketch_rag_overview_contact_sheet.png",
        "- rendered_pdf_qa_contact_sheet.png",
        f"- {glb_path.name if glb_path else 'GLB export unavailable'}",
        "",
        "## Remaining risk",
        "",
        "- Single-image side/back proportions are still estimated.",
        "- Curved corner glass is approximated as a faceted wrap strip.",
        "- Physical build validation is still required before calling it official quality.",
    ]
    (output_dir / "sketch_rag_papercraft_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sketch-manifest", type=Path, default=DEFAULT_SKETCH)
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    sketch = json.loads(args.sketch_manifest.read_text(encoding="utf-8"))
    sketch_dir = args.sketch_manifest.parent
    query_path = build_query_packet(sketch, args.output_dir)
    rag = run_rag(query_path, args.kb_dir, args.output_dir)
    spec = design_spec(rag)
    (args.output_dir / "design_spec_from_sketch_rag.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    make_proxy_preview(args.output_dir)
    print_pages = make_print_pages(spec, sketch_dir, args.output_dir)
    instruction_pages = make_instruction_pages(spec, sketch_dir, args.output_dir)
    overview = make_contact_sheet(args.output_dir, sketch_dir)
    rendered = []
    rendered += render_pdf(args.output_dir / "printable_net_sketch_rag.pdf", args.output_dir / "rendered_pdf_checks", max_pages=4)
    rendered += render_pdf(args.output_dir / "assembly_instructions_sketch_rag.pdf", args.output_dir / "rendered_pdf_checks", max_pages=4)
    qa = make_pdf_qa_contact(rendered, args.output_dir) if rendered else None
    glb_path = export_proxy_glb(args.output_dir)
    write_report(args.output_dir, spec, rag, glb_path)
    summary = {
        "status": "sketch_rag_papercraft_generated_needs_physical_validation",
        "output_dir": str(args.output_dir.resolve()),
        "print_pages": [str(p) for p in print_pages],
        "instruction_pages": [str(p) for p in instruction_pages],
        "overview_contact_sheet": str(overview),
        "pdf_qa_contact_sheet": str(qa) if qa else None,
        "glb": str(glb_path) if glb_path else None,
        "top_rag_reference": spec["rag_references"][0] if spec["rag_references"] else None,
        "part_count": len(spec["parts"]),
    }
    (args.output_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
