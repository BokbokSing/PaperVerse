#!/usr/bin/env python3
"""Sketch + RAG papercraft generator for a circular pavilion / round colonnade."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_sketch_rag_papercraft import (  # noqa: E402
    BLUE,
    CUT,
    FOLD,
    GREEN,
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


DEFAULT_IMAGE = Path("/var/folders/wz/ss9_lqfs4dq4dx4z8k6f7d9w0000gn/T/codex-clipboard-f1dca5b5-670f-477f-84b4-c2a3ec2abc6b.png")
DEFAULT_KB = ROOT / "outputs" / "papercraft_rag_kb_v1"
DEFAULT_OUTPUT = ROOT / "outputs" / "circular_pavilion_rag_papercraft_v1"

# ---------------------------------------------------------------------------
# Drawing style
# ---------------------------------------------------------------------------
FONT_H1 = font(46, True)
FONT_H2 = font(30, True)
FONT_BODY = font(22)
FONT_SMALL = font(17)
FONT_TINY = font(14)

WOOD = (116, 78, 58, 255)
WOOD_DARK = (66, 42, 34, 255)
WOOD_LIGHT = (166, 123, 92, 255)
ROOF = (59, 73, 76, 255)
ROOF_LIGHT = (100, 118, 119, 255)
ROOF_DARK = (28, 36, 39, 255)
STONE = (218, 210, 190, 255)
STONE_DARK = (142, 134, 116, 255)
GRASS = (188, 168, 95, 255)
SKY = (196, 224, 255, 255)
TAB_FILL = (255, 247, 229, 255)

FPS = 24
VIDEO_SIZE = (1920, 1080)
FIT_TOLERANCE_PCT = 1.0

# ---------------------------------------------------------------------------
# Assembly narrative
# ---------------------------------------------------------------------------

SHEET_FLOW = [
    {
        "sheet": "Sheet 1",
        "parts": "S1 deck, A2 lower ring, A4 upper ring",
        "module": "M1 base deck + M2/M4 colonnade rings",
        "action": "cut rings, score vertical facets, wrap into cylinders",
    },
    {
        "sheet": "Sheet 2",
        "parts": "A3 lower roof sectors x24",
        "module": "M3 lower roof module",
        "action": "combine with Sheet 5 S2 support ring",
    },
    {
        "sheet": "Sheet 3",
        "parts": "A5 upper roof sectors x24",
        "module": "M5 upper roof module",
        "action": "combine with Sheet 5 S3 ring and S4 spacer",
    },
    {
        "sheet": "Sheet 4",
        "parts": "B1 columns, B2/B3 railings, B4/B5 roof ribs",
        "module": "M6 visual applique set",
        "action": "attach after the structural shells are stable",
    },
    {
        "sheet": "Sheet 5",
        "parts": "S2/S3 support rings, S4 spacer strips",
        "module": "hidden support system",
        "action": "install inside A3/A5 roof modules before final closure",
    },
]

VIDEO_STAGE_USES = [
    ("Sheets 1-5", "Sort printed parts into M1-M6 before folding."),
    ("Sheet 1", "S1 becomes the deck; A2/A4 are still flat ring strips."),
    ("Sheet 1 + Sheet 4", "A2 side tab closes a cylinder; top/bottom glue bands attach to S1 and M3."),
    ("Sheet 2 + Sheet 5", "A3 side tabs close a 24-sided frustum around S2; lower lip glues to A2."),
    ("Sheet 1 + M3", "A4 ring glues to the flat landing on M3, centered by the alignment line."),
    ("Sheet 3 + Sheet 5", "A5 closes around S3; S4 spacer glues between the upper and lower roof levels."),
    ("Sheet 4", "B3/B4/B5 details attach after the structure is stable."),
    ("All sheets", "Check final front shape and top ring alignment."),
]

# ---------------------------------------------------------------------------
# Geometry contract
#
# These numbers are the physical closure contract for the current prototype.
# The roof-sector edge sums are derived from the ring-strip lengths, instead
# of being hand-picked visual sizes. This keeps the printable net buildable.
# ---------------------------------------------------------------------------
A2_PANEL_COUNT = 24
A4_PANEL_COUNT = 16
ROOF_SECTOR_COUNT = 24
A2_STRIP_RECT = (190, 1350, 2180, 1635)
A4_STRIP_RECT = (260, 1900, 1780, 2125)
A2_CIRCUMFERENCE = A2_STRIP_RECT[2] - A2_STRIP_RECT[0]
A4_CIRCUMFERENCE = A4_STRIP_RECT[2] - A4_STRIP_RECT[0]
A3_OUTER_W = round(A2_CIRCUMFERENCE / ROOF_SECTOR_COUNT)
A3_INNER_W = round(A4_CIRCUMFERENCE / ROOF_SECTOR_COUNT)
A5_OUTER_W = A3_INNER_W
A5_INNER_W = 30
S2_RADIUS = round((A3_INNER_W * ROOF_SECTOR_COUNT) / (2 * math.pi))
S3_RADIUS = round((A5_INNER_W * ROOF_SECTOR_COUNT) / (2 * math.pi))
S4_RADIUS = 62


# ---------------------------------------------------------------------------
# Low-level drawing helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def line(draw: ImageDraw.ImageDraw, pts: list[tuple[int, int]], fill=INK, width: int = 5) -> None:
    if len(pts) >= 2:
        draw.line(pts, fill=fill, width=width, joint="curve")


def polygon(draw: ImageDraw.ImageDraw, pts: list[tuple[int, int]], fill=None, outline=INK, width: int = 5) -> None:
    draw.polygon(pts, fill=fill)
    line(draw, pts + [pts[0]], outline, width)


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], fill=RED, width: int = 5) -> None:
    draw.line((start[0], start[1], end[0], end[1]), fill=fill, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    head = 18 + width
    left = (int(end[0] - head * math.cos(angle - 0.55)), int(end[1] - head * math.sin(angle - 0.55)))
    right = (int(end[0] - head * math.cos(angle + 0.55)), int(end[1] - head * math.sin(angle + 0.55)))
    draw.polygon([end, left, right], fill=fill)


def label(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, color=RED) -> None:
    bbox = draw.textbbox((0, 0), text, font=FONT_SMALL)
    draw.rounded_rectangle((x, y, x + bbox[2] - bbox[0] + 24, y + 32), radius=12, fill=color)
    draw.text((x + 12, y + 7), text, font=FONT_SMALL, fill=PAPER)


def arc_points(cx: int, cy: int, rx: int, ry: int, start: float, end: float, steps: int = 60) -> list[tuple[int, int]]:
    pts = []
    for i in range(steps + 1):
        a = start + (end - start) * i / steps
        pts.append((int(cx + math.cos(a) * rx), int(cy + math.sin(a) * ry)))
    return pts


def ellipse_band_polygon(cx: int, cy_top: int, rx_top: int, ry_top: int, cy_bot: int, rx_bot: int, ry_bot: int) -> list[tuple[int, int]]:
    top = arc_points(cx, cy_top, rx_top, ry_top, math.pi, 2 * math.pi, 72)
    bot = arc_points(cx, cy_bot, rx_bot, ry_bot, 2 * math.pi, math.pi, 72)
    return top + bot


def draw_column(draw: ImageDraw.ImageDraw, x: int, y0: int, y1: int, width: int = 22, shade: float = 1.0) -> None:
    col = tuple(max(0, min(255, int(c * shade))) for c in WOOD_LIGHT[:3]) + (255,)
    draw.rounded_rectangle((x - width // 2, y0, x + width // 2, y1), radius=width // 2, fill=col, outline=WOOD_DARK, width=3)
    draw.ellipse((x - width, y0 - 8, x + width, y0 + 10), fill=WOOD, outline=WOOD_DARK, width=2)
    draw.rectangle((x - width, y1 - 10, x + width, y1 + 6), fill=WOOD, outline=WOOD_DARK, width=2)


def draw_roof_surface(draw: ImageDraw.ImageDraw, cx: int, top_y: int, bot_y: int, top_rx: int, bot_rx: int, *, rib_count: int = 28) -> list[tuple[int, int]]:
    poly = ellipse_band_polygon(cx, top_y, top_rx, 28, bot_y, bot_rx, 48)
    polygon(draw, poly, fill=ROOF, outline=CUT, width=5)
    # Dense radial ribs, like the source photo.
    for i in range(rib_count + 1):
        t = i / rib_count
        x0 = int(cx - top_rx + 2 * top_rx * t)
        x1 = int(cx - bot_rx + 2 * bot_rx * t)
        draw.line((x0, top_y, x1, bot_y), fill=ROOF_LIGHT, width=3)
    draw.arc((cx - bot_rx, bot_y - 50, cx + bot_rx, bot_y + 50), 0, 180, fill=ROOF_DARK, width=8)
    draw.arc((cx - top_rx, top_y - 28, cx + top_rx, top_y + 28), 0, 180, fill=ROOF_DARK, width=5)
    return poly


def draw_railing(draw: ImageDraw.ImageDraw, x0: int, y: int, x1: int, *, count: int = 18) -> None:
    draw.line((x0, y, x1, y), fill=WOOD_DARK, width=5)
    draw.line((x0, y + 46, x1, y + 46), fill=WOOD_DARK, width=4)
    step = (x1 - x0) / count
    for i in range(count + 1):
        x = int(x0 + i * step)
        draw.line((x, y + 4, x, y + 43), fill=WOOD, width=3)


def draw_pavilion_shape(img: Image.Image, *, numbered: bool = False, stage: int = 7) -> dict[str, Any]:
    d = ImageDraw.Draw(img)
    parts: dict[str, Any] = {}
    cx = 850
    # Ground/base.
    if stage >= 1:
        d.ellipse((125, 1515, 1575, 1715), fill=STONE, outline=CUT, width=5)
        d.arc((125, 1515, 1575, 1715), 0, 180, fill=STONE_DARK, width=5)
        parts["S1 circular display base / deck"] = {"poly": [(125, 1615), (850, 1515), (1575, 1615), (850, 1715)]}
    # Lower colonnade.
    if stage >= 2:
        for i in range(24):
            t = (i - 11.5) / 11.5
            if abs(t) > 1.03:
                continue
            x = int(cx + t * 585)
            y0 = int(1025 + abs(t) * 70)
            y1 = int(1540 - abs(t) * 50)
            draw_column(d, x, y0, y1, width=20, shade=0.78 + 0.22 * (1 - abs(t)))
        draw_railing(d, 265, 1360, 1435, count=26)
        draw_railing(d, 325, 1485, 1375, count=24)
        parts["A2 lower 24-facet colonnade ring shell"] = {"poly": [(245, 1015), (1455, 1015), (1375, 1545), (325, 1545)]}
        parts["B1 lower columns applique x24"] = {"poly": [(255, 1025), (1445, 1025), (1370, 1535), (330, 1535)]}
        parts["B2 lower railing applique"] = {"poly": [(280, 1360), (1420, 1360), (1375, 1540), (325, 1540)]}
    # Lower roof.
    if stage >= 3:
        lower_roof = draw_roof_surface(d, cx, 800, 1050, 360, 670, rib_count=30)
        parts["A3 lower conical roof frustum x24"] = {"poly": lower_roof}
        parts["B4 lower roof rib overlay"] = {"poly": lower_roof}
    # Upper colonnade.
    if stage >= 4:
        d.ellipse((475, 640, 1225, 750), fill=(80, 58, 50, 255), outline=CUT, width=4)
        for i in range(16):
            t = (i - 7.5) / 7.5
            x = int(cx + t * 320)
            y0 = int(560 + abs(t) * 28)
            y1 = int(805 - abs(t) * 22)
            draw_column(d, x, y0, y1, width=18, shade=0.8 + 0.2 * (1 - abs(t)))
        draw_railing(d, 540, 715, 1160, count=16)
        parts["A4 upper 16-facet colonnade ring shell"] = {"poly": [(500, 545), (1200, 545), (1160, 810), (540, 810)]}
        parts["B3 upper railing applique"] = {"poly": [(540, 710), (1160, 710), (1140, 790), (560, 790)]}
    # Upper roof.
    if stage >= 5:
        upper_roof = draw_roof_surface(d, cx, 360, 560, 255, 425, rib_count=24)
        d.ellipse((450, 535, 1250, 635), outline=ROOF_DARK, width=8)
        parts["A5 upper conical roof cap x24"] = {"poly": upper_roof}
        parts["B5 upper roof rib overlay"] = {"poly": upper_roof}
    # Support and alignment annotations are conceptual in front view.
    if stage >= 6:
        dashed(d, (230, 1535), (1470, 1535), fill=GREEN, width=4)
        dashed(d, (500, 825), (1200, 825), fill=GREEN, width=4)
        dashed(d, (560, 575), (1140, 575), fill=GREEN, width=4)
        parts["S2 lower roof internal support ring"] = {"poly": [(445, 790), (1255, 790), (1255, 870), (445, 870)]}
        parts["S3 upper roof internal support ring"] = {"poly": [(570, 540), (1130, 540), (1130, 610), (570, 610)]}
        parts["S4 center spacer post"] = {"poly": [(820, 560), (880, 560), (880, 1535), (820, 1535)]}
    if numbered:
        positions = {
            "S1 circular display base / deck": (655, 1740),
            "A2 lower 24-facet colonnade ring shell": (110, 1160),
            "B1 lower columns applique x24": (1090, 1170),
            "B2 lower railing applique": (1080, 1430),
            "A3 lower conical roof frustum x24": (650, 900),
            "B4 lower roof rib overlay": (1130, 890),
            "A4 upper 16-facet colonnade ring shell": (1160, 600),
            "B3 upper railing applique": (1090, 760),
            "A5 upper conical roof cap x24": (650, 390),
            "B5 upper roof rib overlay": (1110, 420),
            "S2 lower roof internal support ring": (130, 835),
            "S3 upper roof internal support ring": (165, 565),
            "S4 center spacer post": (500, 1240),
        }
        for i, (name, payload) in enumerate(parts.items(), start=1):
            poly = payload["poly"]
            anchor = (int(sum(p[0] for p in poly) / len(poly)), int(sum(p[1] for p in poly) / len(poly)))
            x, y = positions.get(name, (anchor[0], anchor[1]))
            color = RED if name[0] in "AS" else BLUE
            d.line((x + 15, y + 15, anchor[0], anchor[1]), fill=color, width=3)
            label(d, x, y, f"{i:02d} {name}", color)
    d.text((80, 1885), "Conventions: black = cut/profile, dashed green = internal alignment ring, blue/red labels = applique/support vs structural parts.", font=FONT_BODY, fill=MUTED)
    return parts


def make_three_view(output_dir: Path) -> Path:
    img = Image.new("RGBA", (1900, 1320), PAPER)
    d = ImageDraw.Draw(img)
    d.text((60, 45), "Circular Pavilion - Papercraft Planning Views", font=FONT_H1, fill=INK)
    d.text((60, 98), "Front controls two roof frustums; side checks overhang depth; top footprint controls 24/16 facet rings.", font=FONT_BODY, fill=MUTED)
    for title, x in [("Front elevation", 70), ("Side depth", 690), ("Top footprint", 1310)]:
        d.rounded_rectangle((x, 165, x + 520, 1160), radius=18, outline=(205, 214, 226, 255), width=3, fill=PAPER)
        d.text((x + 25, 200), title, font=FONT_H2, fill=INK)
        d.line((x + 25, 244, x + 495, 244), fill=(226, 232, 240, 255), width=3)
    # Front miniature.
    mini = Image.new("RGBA", (1700, 2100), PAPER)
    draw_pavilion_shape(mini, stage=7)
    crop = mini.crop((80, 260, 1620, 1800)).resize((470, 470), Image.Resampling.LANCZOS)
    img.alpha_composite(crop.convert("RGBA"), (95, 350))
    # Side profile.
    sx = 950
    d.ellipse((sx - 260, 910, sx + 260, 990), fill=STONE, outline=CUT, width=4)
    for x in [sx - 150, sx - 55, sx + 55, sx + 150]:
        draw_column(d, x, 610, 915, width=16)
    polygon(d, [(sx - 300, 610), (sx + 300, 610), (sx + 160, 460), (sx - 160, 460)], fill=ROOF, outline=CUT, width=4)
    for x in [sx - 95, sx, sx + 95]:
        draw_column(d, x, 370, 520, width=14)
    polygon(d, [(sx - 180, 370), (sx + 180, 370), (sx + 110, 260), (sx - 110, 260)], fill=ROOF, outline=CUT, width=4)
    d.text((730, 1015), "two stacked roof frustums", font=FONT_SMALL, fill=MUTED)
    # Top view rings.
    cx, cy = 1570, 605
    for r, color, label_text in [(250, CUT, "lower eave 24 facets"), (165, WOOD, "upper drum 16 facets"), (95, GREEN, "support rings")]:
        pts = [(int(cx + math.cos(2 * math.pi * i / 24) * r), int(cy + math.sin(2 * math.pi * i / 24) * r)) for i in range(24)]
        line(d, pts + [pts[0]], fill=color, width=4)
        d.text((cx - r, cy + r + 18), label_text, font=FONT_SMALL, fill=color if color != CUT else INK)
    for i in range(24):
        a = 2 * math.pi * i / 24
        d.line((cx, cy, cx + int(math.cos(a) * 250), cy + int(math.sin(a) * 250)), fill=(80, 80, 80, 70), width=1)
    out = output_dir / "circular_pavilion_three_view_planning_sketch.png"
    img.convert("RGB").save(out, quality=95)
    return out


def make_sketch_pack(image_path: Path, output_dir: Path) -> dict[str, Any]:
    source = Image.open(image_path).convert("RGB")
    source_thumb = ImageOps.contain(source, (650, 500), Image.Resampling.LANCZOS)
    source_thumb.save(output_dir / "source_image_thumb.png")
    W, H, scale = 1700, 2100, 2
    structural = Image.new("RGBA", (W, H), PAPER)
    d = ImageDraw.Draw(structural)
    d.text((80, 58), "Circular Pavilion - Structural Sketch", font=FONT_H1, fill=INK)
    d.text((80, 112), "Abstracted as circular deck + lower colonnade + lower roof frustum + upper colonnade + upper roof cap.", font=FONT_BODY, fill=MUTED)
    parts = draw_pavilion_shape(structural, numbered=False, stage=7)
    structural_path = output_dir / "circular_pavilion_structural_sketch.png"
    structural.resize((W * scale, H * scale), Image.Resampling.LANCZOS).convert("RGB").save(structural_path, quality=95)
    numbered = Image.new("RGBA", (W, H), PAPER)
    d = ImageDraw.Draw(numbered)
    d.text((80, 58), "Circular Pavilion - Numbered Semantic Parts", font=FONT_H1, fill=INK)
    d.text((80, 112), "Part map before CAD-style circular ring and conical-frustum paper layout.", font=FONT_BODY, fill=MUTED)
    draw_pavilion_shape(numbered, numbered=True, stage=7)
    numbered_path = output_dir / "circular_pavilion_numbered_parts_sketch.png"
    numbered.resize((W * scale, H * scale), Image.Resampling.LANCZOS).convert("RGB").save(numbered_path, quality=95)
    three = make_three_view(output_dir)
    contact = Image.new("RGB", (2400, 1500), (246, 248, 251))
    cd = ImageDraw.Draw(contact)
    cd.text((60, 45), "Circular pavilion abstraction sheet", font=FONT_H1, fill=INK)
    for (name, path), pos in zip(
        [("source", output_dir / "source_image_thumb.png"), ("structural sketch", structural_path), ("numbered parts", numbered_path), ("three-view plan", three)],
        [(70, 150), (640, 150), (1210, 150), (1780, 150)],
    ):
        im = Image.open(path).convert("RGB")
        thumb = ImageOps.contain(im, (520, 1080), Image.Resampling.LANCZOS)
        contact.paste(thumb, pos)
        cd.text((pos[0], pos[1] + thumb.height + 25), name, font=FONT_BODY, fill=INK)
    contact_path = output_dir / "circular_pavilion_sketch_contact_sheet.png"
    contact.save(contact_path, quality=95)
    manifest = {
        "input_image": str(image_path),
        "part_count": len(parts),
        "parts": [{"id": i + 1, "name": name, "poly": payload["poly"]} for i, (name, payload) in enumerate(parts.items())],
        "outputs": [str(structural_path), str(numbered_path), str(three), str(contact_path)],
        "design_note": "Circular pavilion uses 24-facet lower colonnade, 24 roof frustum panels, 16-facet upper ring, support rings and separate rib/railing appliques.",
    }
    (output_dir / "sketch_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def build_query_packet(manifest: dict[str, Any], output_dir: Path) -> Path:
    query = {
        "object_type": "circular_colonnade_pavilion",
        "image_part_segmentation": {
            "source": "structural_sketch",
            "parts": manifest["parts"],
            "semantic_groups": {
                "structure": ["circular display base/deck", "lower colonnade ring shell", "lower conical roof frustum", "upper colonnade ring shell", "upper roof cap"],
                "applique": ["lower columns", "lower railing", "upper railing", "roof rib overlays"],
                "support": ["lower roof support ring", "upper roof support ring", "center spacer post"],
            },
        },
        "mesh_analysis": {
            "source": "sketch_structural_proxy_before_mesh",
            "quality": "clean_abstracted_round_pavilion_massing",
            "mass_graph": [
                {"id": "display_deck", "type": "display_base round_or_curved compound_base_plate", "facet_count": 24},
                {"id": "lower_colonnade", "type": "cylindrical_tower_shell repeated_window_appliques", "facet_count": 24},
                {"id": "lower_roof", "type": "segmented_dome roof_cap_with_tabs internal_roof_rib", "sector_count": 24},
                {"id": "upper_colonnade", "type": "cylindrical_tower_shell stacked_tower_segments", "facet_count": 16},
                {"id": "upper_roof", "type": "segmented_dome roof_cap_with_tabs", "sector_count": 24},
            ],
            "failure_modes": ["raw_mesh_triangle_unfolding_too_fragmented", "roof_needs_frustum_sectors_not_flat_triangle_fan", "instructions_need_image_cards_not_text_only"],
        },
        "style_features": {
            "archetype": "round_asian_pavilion",
            "roof_type": ["stacked_conical_frustum_roof", "round_or_curved", "segmented_dome"],
            "facade_detail_density": "medium_high",
            "needs_internal_support": True,
            "preferred_templates": [
                "dome_petals",
                "segmented_dome",
                "octagonal_drum",
                "cylindrical_tower_shell",
                "stacked_tower_segments",
                "internal_roof_rib",
                "repeated_window_appliques",
                "roof_cap_with_tabs",
                "display_base",
                "alignment_slot",
            ],
        },
    }
    out = output_dir / "rag_query_from_circular_pavilion_sketch.json"
    out.write_text(json.dumps(query, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def rerank_pavilion_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for case in cases:
        title = str(case.get("title", "")).lower()
        classification = str(case.get("classification", ""))
        tags = set(case.get("structure_tags", []) or [])
        templates = set(case.get("template_candidates", []) or [])
        score = float(case.get("score", 0.0))
        bonus = 0.0
        if "temple of heaven" in title:
            bonus += 1.35
        if "pagoda" in title or "horyuji" in title:
            bonus += 0.7
        if "round_or_curved" in tags:
            bonus += 0.55
        if "dome" in tags:
            bonus += 0.34
        if {"dome_petals", "segmented_dome"} & templates:
            bonus += 0.45
        if "octagonal_drum" in templates:
            bonus += 0.25
        if {"cylindrical_tower_shell", "stacked_tower_segments"} & templates:
            bonus += 0.34
        if {"internal_roof_rib", "repeated_window_appliques"} & templates:
            bonus += 0.42
        if "tower_vertical" in classification:
            bonus -= 0.1
        case = dict(case)
        case["base_score"] = case.get("score", 0.0)
        case["rerank_bonus"] = round(bonus, 4)
        case["score"] = round(score + bonus, 4)
        output.append(case)
    return sorted(output, key=lambda row: row["score"], reverse=True)


def run_rag(query_path: Path, kb_dir: Path, output_dir: Path) -> dict[str, Any]:
    raw = output_dir / "rag_result_raw.json"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "query_papercraft_rag_kb.py"), "--query", str(query_path), "--kb-dir", str(kb_dir), "--top-k", "60", "--output", str(raw)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    result = json.loads(raw.read_text(encoding="utf-8"))
    result["retrieved_cases"] = rerank_pavilion_cases(result.get("retrieved_cases", []))
    result["rerank_note"] = "Circular pavilion rerank: prioritize Temple of Heaven, pagoda/stacked cylindrical shells, roof ribs, round support rings and repeated colonnade/window appliques."
    reranked = output_dir / "rag_result_reranked.json"
    reranked.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def design_spec(rag: dict[str, Any]) -> dict[str, Any]:
    refs = rag.get("retrieved_cases", [])[:6]
    return {
        "version": "circular_pavilion_rag_v1",
        "principle": "Build a round pavilion as stacked faceted rings plus conical-frustum roof sectors; columns, railings and roof ribs are separate applique/support layers.",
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
            {"code": "S1", "name": "circular display base / deck", "layer": "L2_connection_system"},
            {"code": "A2", "name": "lower 24-facet colonnade ring shell", "layer": "L1_main_structure"},
            {"code": "A3", "name": "lower conical roof frustum panels x24", "layer": "L1_main_structure"},
            {"code": "A4", "name": "upper 16-facet colonnade ring shell", "layer": "L1_main_structure"},
            {"code": "A5", "name": "upper conical roof cap panels x24", "layer": "L1_main_structure"},
            {"code": "B1", "name": "lower columns applique x24", "layer": "L4_visual_appliques"},
            {"code": "B2", "name": "lower railing applique", "layer": "L4_visual_appliques"},
            {"code": "B3", "name": "upper railing applique", "layer": "L4_visual_appliques"},
            {"code": "B4", "name": "lower roof rib overlay strips", "layer": "L4_visual_appliques"},
            {"code": "B5", "name": "upper roof rib overlay strips", "layer": "L4_visual_appliques"},
            {"code": "S2", "name": "lower roof internal support ring", "layer": "L2_connection_system"},
            {"code": "S3", "name": "upper roof internal support ring", "layer": "L2_connection_system"},
            {"code": "S4", "name": "center spacer post", "layer": "L2_connection_system"},
        ],
        "assembly_order": [
            "Cut and score all printed parts; keep A3/A5 roof sectors sorted by number.",
            "Build S1 circular display base and add the lower deck alignment ring.",
            "Wrap A2 into a 24-facet lower colonnade ring; attach B1 columns and B2 railings while flat if easier.",
            "Glue A2 onto S1, matching the 24-facet footprint marks.",
            "Pre-curve A3 lower roof sectors and glue them around S2 support ring, then set the roof onto A2.",
            "Wrap A4 into the upper 16-facet colonnade ring and center it on the lower roof.",
            "Pre-curve A5 upper roof sectors around S3 support ring; add S4 spacer post before closing.",
            "Attach B3 railings and B4/B5 roof rib overlays after both roofs are stable.",
        ],
        "official_style_rules_applied": [
            "Temple-of-Heaven style round roofs become conical-frustum sector panels rather than flat triangle fans.",
            "Colonnades are faceted cylindrical rings; columns/railings are appliques to keep the shell buildable.",
            "Internal support rings are required under both roofs because the eaves are wide.",
            "Instruction pages use visual step cards and arrows, not text-only directions.",
            "Simulation starts from printable parts, then folds into rings/roofs before final comparison.",
        ],
    }


def draw_ring_strip(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int], code: str, name: str, glue: GlueNumbers, *, panels: int, columns: bool) -> None:
    x0, y0, x1, y1 = r
    step = (x1 - x0) / panels
    tab_w = max(18, int(step * 0.36))
    for i in range(panels):
        cx = int(x0 + (i + 0.5) * step)
        if i % 2 == 0:
            pts = [(cx - tab_w, y0), (cx + tab_w, y0), (cx + int(tab_w * 0.75), y0 - 28), (cx - int(tab_w * 0.75), y0 - 28)]
        else:
            pts = [(cx - tab_w, y1), (cx + tab_w, y1), (cx + int(tab_w * 0.75), y1 + 28), (cx - int(tab_w * 0.75), y1 + 28)]
        draw.polygon(pts, fill=TAB_FILL, outline=RED)
    rect(draw, r, (238, 223, 205, 255), CUT, 4)
    for i in range(1, panels):
        x = int(x0 + i * step)
        dashed(draw, (x, y0), (x, y1), width=2)
    dashed(draw, (x0, y0 + 18), (x1, y0 + 18), fill=GREEN, width=2)
    dashed(draw, (x0, y1 - 18), (x1, y1 - 18), fill=GREEN, width=2)
    if columns:
        for i in range(panels):
            x = int(x0 + (i + 0.5) * step)
            draw.rounded_rectangle((x - 8, y0 + 25, x + 8, y1 - 25), radius=6, fill=WOOD_LIGHT, outline=WOOD_DARK, width=2)
            draw.ellipse((x - 15, y0 + 14, x + 15, y0 + 38), fill=WOOD, outline=WOOD_DARK, width=2)
            draw.rectangle((x - 16, y1 - 34, x + 16, y1 - 22), fill=WOOD, outline=WOOD_DARK, width=2)
    add_tab(draw, "left", r, glue, length=42)
    add_tab(draw, "right", r, glue, length=42)
    part_label(draw, x0 + 12, y0 + 12, code, name, RED if code.startswith("A") else BLUE)
    draw.text((x0 + 12, y1 - 34), "green dashed bands = edge glue to adjacent module", font=FONT_TINY, fill=GREEN)


def draw_roof_sector_sheet(draw: ImageDraw.ImageDraw, x: int, y: int, code: str, name: str, glue: GlueNumbers, *, count: int, h: int, inner_w: int, outer_w: int) -> None:
    part_label(draw, x, y - 55, code, name, RED)
    gap_x = outer_w + 34
    gap_y = h + 85
    cols = 8
    for i in range(count):
        cx = x + outer_w // 2 + (i % cols) * gap_x
        yy = y + (i // cols) * gap_y
        pts = [(cx - inner_w // 2, yy), (cx + inner_w // 2, yy), (cx + outer_w // 2, yy + h), (cx - outer_w // 2, yy + h)]
        tab = max(12, int(outer_w * 0.16))
        tab_pts = [pts[1], (pts[1][0] + tab, pts[1][1] + 15), (pts[2][0] + tab, pts[2][1] - 15), pts[2]]
        draw.polygon(tab_pts, fill=TAB_FILL, outline=BLUE)
        polygon(draw, pts, fill=ROOF if i % 2 else ROOF_LIGHT, outline=CUT, width=3)
        draw.line((cx, yy, cx, yy + h), fill=ROOF_DARK, width=2)
        dashed(draw, pts[0], pts[3], width=2)
        dashed(draw, pts[1], pts[2], width=2)
        marker(draw, cx, yy + h + 22, glue.next(), BLUE)
        draw.text((cx - 25, yy + h // 2 - 8), f"{code}-{i + 1:02d}", font=FONT_TINY, fill=PAPER)


def draw_applique_strip(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int], code: str, name: str, glue: GlueNumbers, *, kind: str) -> None:
    fill = (244, 235, 223, 255) if kind != "roof_rib" else (225, 233, 231, 255)
    rect(draw, r, fill, CUT, 4)
    x0, y0, x1, y1 = r
    if kind == "railing":
        draw.line((x0 + 20, y0 + 28, x1 - 20, y0 + 28), fill=WOOD_DARK, width=5)
        draw.line((x0 + 20, y1 - 28, x1 - 20, y1 - 28), fill=WOOD_DARK, width=4)
        for x in range(x0 + 45, x1 - 30, 55):
            draw.line((x, y0 + 32, x, y1 - 32), fill=WOOD, width=3)
    elif kind == "columns":
        for x in range(x0 + 42, x1 - 20, 65):
            draw.rounded_rectangle((x - 7, y0 + 18, x + 7, y1 - 18), radius=5, fill=WOOD_LIGHT, outline=WOOD_DARK, width=2)
    else:
        for x in range(x0 + 35, x1 - 20, 56):
            draw.line((x, y1 - 12, x + 22, y0 + 12), fill=ROOF_DARK, width=4)
    add_tab(draw, "left", r, glue, length=36)
    add_tab(draw, "right", r, glue, length=36)
    part_label(draw, x0 + 12, y0 + 12, code, name, BLUE)


def draw_support_sheet(draw: ImageDraw.ImageDraw, cx: int, cy: int) -> None:
    rings = [
        (S2_RADIUS, RED, "S2 lower roof inner/landing ring", 38),
        (S3_RADIUS, BLUE, "S3 upper roof inner collar", 26),
        (S4_RADIUS, GREEN, "S4 center spacer collar", 22),
    ]
    for idx, (r, color, text, band) in enumerate(rings, start=1):
        outer = [(int(cx + math.cos(2 * math.pi * i / 24) * r), int(cy + math.sin(2 * math.pi * i / 24) * r)) for i in range(24)]
        inner_r = max(24, r - band)
        inner = [(int(cx + math.cos(2 * math.pi * i / 24) * inner_r), int(cy + math.sin(2 * math.pi * i / 24) * inner_r)) for i in range(24)]
        draw.polygon(outer, fill=(255, 247, 229, 255), outline=None)
        draw.polygon(inner, fill=PAPER, outline=None)
        line(draw, outer + [outer[0]], fill=color, width=4)
        line(draw, inner + [inner[0]], fill=color, width=3)
        for i in range(0, 24, 3):
            dashed(draw, inner[i], outer[i], fill=color, width=2)
        draw.text((cx + r + 34, cy - 80 + idx * 45), text, font=FONT_BODY, fill=color)
    draw.text((cx - 360, cy + 455), "Cut each support as a thin ring. Narrow roof edges glue to S2/S3; wide roof edges glue to the ring below.", font=FONT_BODY, fill=MUTED)


def draw_printed_parts_spread(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=18, fill=(252, 253, 255, 255), outline=(205, 214, 226, 255), width=3)
    draw.text((x0 + 26, y0 + 24), "Printed parts spread before folding", font=FONT_H2, fill=INK)
    # S1 base.
    draw.ellipse((x0 + 55, y0 + 115, x0 + 360, y0 + 245), fill=STONE, outline=CUT, width=3)
    part_label(draw, x0 + 75, y0 + 125, "S1", "deck", RED)
    # A2/A4 ring strips.
    ring1 = (x0 + 430, y0 + 105, x1 - 55, y0 + 205)
    ring2 = (x0 + 430, y0 + 250, x1 - 220, y0 + 335)
    for r, code, panels in [(ring1, "A2", 24), (ring2, "A4", 16)]:
        rect(draw, r, (238, 223, 205, 255), CUT, 3)
        step = (r[2] - r[0]) / panels
        for i in range(1, panels):
            xx = int(r[0] + i * step)
            dashed(draw, (xx, r[1]), (xx, r[3]), width=1)
        for i in range(panels):
            xx = int(r[0] + (i + 0.5) * step)
            draw.line((xx, r[1] + 18, xx, r[3] - 18), fill=WOOD, width=2)
        part_label(draw, r[0] + 8, r[1] + 8, code, "colonnade ring", RED)
    # Roof sectors.
    for group, (sx, sy, code, h, iw, ow, rows) in enumerate(
        [
            (x0 + 80, y0 + 355, "A3", 135, 18, 42, 2),
            (x0 + 700, y0 + 360, "A5", 105, 12, 32, 2),
        ]
    ):
        part_label(draw, sx, sy - 38, code, "roof sectors x24", RED)
        for i in range(12):
            cx = sx + 32 + (i % 6) * 78
            yy = sy + (i // 6) * (h + 34)
            pts = [(cx - iw // 2, yy), (cx + iw // 2, yy), (cx + ow // 2, yy + h), (cx - ow // 2, yy + h)]
            polygon(draw, pts, fill=ROOF if i % 2 else ROOF_LIGHT, outline=CUT, width=2)
            draw.line((cx, yy, cx, yy + h), fill=ROOF_DARK, width=1)
    # Detail strips and support rings.
    for i, (yy, code, name, color) in enumerate(
        [
            (y1 - 210, "B1/B2/B3", "columns and railings", BLUE),
            (y1 - 150, "B4/B5", "roof rib strips", BLUE),
        ]
    ):
        r = (x0 + 75, yy, x1 - 520, yy + 38)
        rect(draw, r, (244, 235, 223, 255), color, 2)
        for xx in range(r[0] + 30, r[2] - 20, 55):
            draw.line((xx, r[1] + 5, xx + 16, r[3] - 5), fill=WOOD_DARK if i == 0 else ROOF_DARK, width=2)
        part_label(draw, r[0] + 8, r[1] + 5, code, name, color)
    cx, cy = x1 - 250, y1 - 150
    for rr, color, code in [(110, RED, "S2"), (76, BLUE, "S3"), (40, GREEN, "S4")]:
        pts = [(int(cx + math.cos(2 * math.pi * i / 24) * rr), int(cy + math.sin(2 * math.pi * i / 24) * rr)) for i in range(24)]
        line(draw, pts + [pts[0]], fill=color, width=2)
        draw.text((cx + rr + 8, cy - rr // 2), code, font=FONT_SMALL, fill=color)


def draw_sheet_flow_map(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=22, fill=(252, 253, 255, 255), outline=(205, 214, 226, 255), width=3)
    draw.text((x0 + 30, y0 + 28), "Sheet-to-Subassembly Map", font=FONT_H2, fill=INK)
    draw.text((x0 + 30, y0 + 70), "Read this before assembly: sheets are not assembled in page order only; some sheets combine into hidden modules.", font=FONT_BODY, fill=MUTED)
    height = y1 - y0
    start_y = y0 + 120
    row_h = min(112, max(84, (height - 215) // max(1, len(SHEET_FLOW))))
    row_box_h = min(92, row_h - 12)
    for idx, row in enumerate(SHEET_FLOW):
        yy = start_y + idx * row_h
        shade = (255, 248, 248, 255) if idx % 2 == 0 else (248, 251, 255, 255)
        draw.rounded_rectangle((x0 + 30, yy, x1 - 30, yy + row_box_h), radius=16, fill=shade, outline=(220, 226, 235, 255), width=2)
        draw.rounded_rectangle((x0 + 50, yy + 16, x0 + 185, yy + 64), radius=14, fill=RED if idx != 3 else BLUE)
        draw.text((x0 + 72, yy + 30), row["sheet"], font=FONT_SMALL, fill=PAPER)
        draw.text((x0 + 225, yy + 13), row["parts"], font=FONT_SMALL, fill=INK)
        draw.line((x0 + 555, yy + 42, x0 + 650, yy + 42), fill=RED, width=4)
        draw.polygon([(x0 + 650, yy + 42), (x0 + 630, yy + 30), (x0 + 630, yy + 54)], fill=RED)
        draw.text((x0 + 675, yy + 13), row["module"], font=FONT_SMALL, fill=INK)
        draw.text((x0 + 675, yy + 47), row["action"], font=FONT_TINY, fill=MUTED)
    # Cross-sheet combination callouts.
    callout_y = min(y1 - 92, start_y + len(SHEET_FLOW) * row_h + 12)
    draw.rounded_rectangle((x0 + 45, callout_y, x1 - 45, callout_y + 70), radius=16, fill=(244, 250, 247, 255), outline=GREEN, width=3)
    draw.text((x0 + 70, callout_y + 14), "Critical joins:", font=FONT_BODY, fill=GREEN)
    draw.text((x0 + 250, callout_y + 14), "Sheet 2 A3 + Sheet 5 S2 = lower roof module; Sheet 3 A5 + Sheet 5 S3/S4 = upper roof module.", font=FONT_BODY, fill=INK)


def draw_subassembly_flow(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=22, fill=(252, 253, 255, 255), outline=(205, 214, 226, 255), width=3)
    draw.text((x0 + 30, y0 + 28), "Intermediate Modules Before Final Assembly", font=FONT_H2, fill=INK)
    cards = [
        ("M1", "S1 deck", "Sheet 1", (x0 + 55, y0 + 130)),
        ("M2", "A2 lower colonnade ring", "Sheet 1 + B1/B2 from Sheet 4", (x0 + 385, y0 + 130)),
        ("M3", "A3 lower roof module", "Sheet 2 + S2 from Sheet 5", (x0 + 780, y0 + 130)),
        ("M4", "A4 upper ring", "Sheet 1", (x0 + 55, y0 + 425)),
        ("M5", "A5 upper roof module", "Sheet 3 + S3/S4 from Sheet 5", (x0 + 385, y0 + 425)),
        ("M6", "final applique pass", "Sheet 4 B3/B4/B5", (x0 + 780, y0 + 425)),
    ]
    for code, title, source, (cx0, cy0) in cards:
        draw.rounded_rectangle((cx0, cy0, cx0 + 300, cy0 + 210), radius=18, fill=PAPER, outline=(214, 222, 232, 255), width=3)
        draw.rounded_rectangle((cx0 + 20, cy0 + 18, cx0 + 84, cy0 + 52), radius=12, fill=RED if code != "M6" else BLUE)
        draw.text((cx0 + 38, cy0 + 27), code, font=FONT_TINY, fill=PAPER)
        draw.text((cx0 + 20, cy0 + 70), title, font=FONT_SMALL, fill=INK)
        draw.text((cx0 + 20, cy0 + 102), source, font=FONT_TINY, fill=MUTED)
        if code == "M1":
            draw.ellipse((cx0 + 68, cy0 + 138, cx0 + 232, cy0 + 185), fill=STONE, outline=CUT, width=2)
        elif code in {"M2", "M4"}:
            rr = (cx0 + 45, cy0 + 132, cx0 + 255, cy0 + 178)
            rect(draw, rr, (238, 223, 205, 255), CUT, 2)
            for xx in range(rr[0] + 14, rr[2], 18):
                draw.line((xx, rr[1] + 4, xx, rr[3] - 4), fill=WOOD, width=2)
        elif code in {"M3", "M5"}:
            pts = [(cx0 + 35, cy0 + 180), (cx0 + 265, cy0 + 180), (cx0 + 210, cy0 + 122), (cx0 + 90, cy0 + 122)]
            polygon(draw, pts, fill=ROOF, outline=CUT, width=2)
            for xx in range(cx0 + 70, cx0 + 245, 25):
                draw.line((xx, cy0 + 122, xx - 20, cy0 + 180), fill=ROOF_LIGHT, width=2)
        else:
            rect(draw, (cx0 + 42, cy0 + 132, cx0 + 260, cy0 + 170), (244, 235, 223, 255), BLUE, 2)
            for xx in range(cx0 + 60, cx0 + 245, 30):
                draw.line((xx, cy0 + 136, xx + 12, cy0 + 166), fill=ROOF_DARK, width=2)
    arrow_pairs = [((x0 + 355, y0 + 235), (x0 + 385, y0 + 235)), ((x0 + 720, y0 + 235), (x0 + 780, y0 + 235)), ((x0 + 355, y0 + 530), (x0 + 385, y0 + 530)), ((x0 + 720, y0 + 530), (x0 + 780, y0 + 530))]
    for p0, p1 in arrow_pairs:
        draw.line((p0[0], p0[1], p1[0], p1[1]), fill=RED, width=4)
        draw.polygon([(p1[0], p1[1]), (p1[0] - 14, p1[1] - 9), (p1[0] - 14, p1[1] + 9)], fill=RED)
    if x1 - x0 > 1600:
        panel = (x0 + 1210, y0 + 130, x1 - 55, y0 + 720)
        draw.rounded_rectangle(panel, radius=20, fill=(255, 248, 239, 255), outline=(224, 173, 99, 255), width=3)
        draw.text((panel[0] + 30, panel[1] + 28), "Final Stack Order", font=FONT_H2, fill=INK)
        stack = [
            ("M5", "upper roof module", "Sheet 3 + Sheet 5"),
            ("M4", "upper ring", "Sheet 1"),
            ("M3", "lower roof module", "Sheet 2 + Sheet 5"),
            ("M2", "lower colonnade ring", "Sheet 1 + Sheet 4"),
            ("M1", "deck / base", "Sheet 1"),
        ]
        sx = panel[0] + 72
        sy = panel[1] + 105
        for i, (code, title, source) in enumerate(stack):
            yy = sy + i * 84
            draw.rounded_rectangle((sx, yy, panel[2] - 60, yy + 58), radius=14, fill=PAPER, outline=(214, 222, 232, 255), width=2)
            draw.rounded_rectangle((sx + 18, yy + 14, sx + 78, yy + 44), radius=10, fill=RED)
            draw.text((sx + 34, yy + 21), code, font=FONT_TINY, fill=PAPER)
            draw.text((sx + 95, yy + 10), title, font=FONT_SMALL, fill=INK)
            draw.text((sx + 95, yy + 34), source, font=FONT_TINY, fill=MUTED)
            if i < len(stack) - 1:
                draw.line((sx + 230, yy + 65, sx + 230, yy + 82), fill=RED, width=4)
                draw.polygon([(sx + 230, yy + 82), (sx + 220, yy + 68), (sx + 240, yy + 68)], fill=RED)
        draw.text((panel[0] + 30, panel[3] - 70), "Attach M6 details last, after all shells are aligned and dry.", font=FONT_SMALL, fill=RED)


def draw_sheet_use_badge(draw: ImageDraw.ImageDraw, stage_idx: int, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    title, detail = VIDEO_STAGE_USES[min(stage_idx, len(VIDEO_STAGE_USES) - 1)]
    draw.rounded_rectangle(box, radius=14, fill=(255, 248, 239, 255), outline=(224, 173, 99, 255), width=3)
    draw.text((x0 + 18, y0 + 14), f"Uses: {title}", font=FONT_SMALL, fill=RED)
    draw.text((x0 + 18, y0 + 48), detail, font=FONT_TINY, fill=INK)


def draw_roof_sector_3d_mechanism(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    code: str = "A3",
    support: str = "S2",
    module: str = "M3 lower roof module",
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=22, fill=(252, 253, 255, 255), outline=(205, 214, 226, 255), width=3)
    draw.text((x0 + 30, y0 + 26), f"How {code} roof sectors become a 3D roof", font=FONT_H2, fill=INK)
    draw.text((x0 + 30, y0 + 68), "It is a faceted truncated cone: pre-curve each sector, glue side tabs, then lock the opening with the support ring.", font=FONT_SMALL, fill=MUTED)
    w = x1 - x0
    card_w = int((w - 120) / 3)
    cards = [(x0 + 30 + i * (card_w + 30), y0 + 125, x0 + 30 + i * (card_w + 30) + card_w, y1 - 95) for i in range(3)]
    titles = ["1. flat sector", "2. side tabs close", "3. support ring locks shape"]
    for i, card in enumerate(cards):
        draw.rounded_rectangle(card, radius=18, fill=PAPER, outline=(214, 222, 232, 255), width=3)
        draw.text((card[0] + 20, card[1] + 18), titles[i], font=FONT_SMALL, fill=INK)
        if i < 2:
            arrow(draw, (card[2] + 8, (card[1] + card[3]) // 2), (card[2] + 28, (card[1] + card[3]) // 2), fill=RED, width=4)

    # Flat sector with side glue tab.
    c = cards[0]
    cx = (c[0] + c[2]) // 2
    top_y = c[1] + 115
    bottom_y = c[3] - 100
    pts = [(cx - 36, top_y), (cx + 36, top_y), (cx + 108, bottom_y), (cx - 108, bottom_y)]
    tab_pts = [pts[1], (pts[1][0] + 42, pts[1][1] + 28), (pts[2][0] + 42, pts[2][1] - 28), pts[2]]
    draw.polygon(tab_pts, fill=TAB_FILL, outline=BLUE)
    polygon(draw, pts, fill=ROOF, outline=CUT, width=4)
    dashed(draw, pts[1], pts[2], width=3)
    draw.text((c[0] + 22, bottom_y + 30), "blue side tab folds behind next sector", font=FONT_TINY, fill=BLUE)
    draw.text((c[0] + 22, bottom_y + 58), "outer wide edge = eave; inner narrow edge = top opening", font=FONT_TINY, fill=MUTED)

    # Repeated sectors closing into a belt.
    c = cards[1]
    base_y = c[3] - 120
    start_x = c[0] + 48
    for i in range(7):
        sx = start_x + i * 45
        pts = [(sx + 12, c[1] + 145), (sx + 42, c[1] + 145), (sx + 78, base_y), (sx - 8, base_y)]
        polygon(draw, pts, fill=ROOF_LIGHT if i % 2 else ROOF, outline=CUT, width=2)
        dashed(draw, pts[1], pts[2], width=1)
    draw.arc((c[0] + 42, c[1] + 120, c[2] - 42, base_y + 120), 200, 340, fill=RED, width=5)
    draw.text((c[0] + 22, base_y + 34), f"Repeat x24: {code}-01 tab glues behind {code}-02, etc.", font=FONT_TINY, fill=INK)
    draw.text((c[0] + 22, base_y + 62), "Leave final seam open until support ring is inserted.", font=FONT_TINY, fill=RED)

    # 3D frustum with support ring and glue lips.
    c = cards[2]
    cx = (c[0] + c[2]) // 2
    top_y = c[1] + 150
    bot_y = c[3] - 150
    top_rx = max(70, int(card_w * 0.18))
    bot_rx = max(135, int(card_w * 0.31))
    body = ellipse_band_polygon(cx, top_y, top_rx, 22, bot_y, bot_rx, 42)
    polygon(draw, body, fill=ROOF, outline=CUT, width=4)
    for i in range(9):
        t = i / 8
        xx0 = int(cx - top_rx + 2 * top_rx * t)
        xx1 = int(cx - bot_rx + 2 * bot_rx * t)
        draw.line((xx0, top_y, xx1, bot_y), fill=ROOF_LIGHT, width=2)
    draw.ellipse((cx - top_rx - 18, top_y - 28, cx + top_rx + 18, top_y + 28), outline=GREEN, width=5)
    draw.text((cx + top_rx + 28, top_y - 12), support, font=FONT_SMALL, fill=GREEN)
    draw.line((cx - bot_rx, bot_y + 38, cx + bot_rx, bot_y + 38), fill=RED, width=5)
    draw.text((c[0] + 22, bot_y + 70), f"{support} is glued inside the roof; lower lip glues to the ring below.", font=FONT_TINY, fill=INK)
    draw.text((c[0] + 22, bot_y + 98), f"Result: {module}, a rigid 3D roof shell.", font=FONT_TINY, fill=RED)


def draw_ring_connection_mechanism(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], *, ring_code: str = "A2") -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=22, fill=(252, 253, 255, 255), outline=(205, 214, 226, 255), width=3)
    draw.text((x0 + 30, y0 + 26), f"How {ring_code} rings become 3D and connect", font=FONT_H2, fill=INK)
    draw.text((x0 + 30, y0 + 68), "A ring is a scored strip: wrap it into a cylinder, close the side tab, then glue its edge bands to the modules above/below.", font=FONT_SMALL, fill=MUTED)
    w = x1 - x0
    left = (x0 + 35, y0 + 135, x0 + int(w * 0.43), y1 - 90)
    mid = (x0 + int(w * 0.46), y0 + 135, x0 + int(w * 0.67), y1 - 90)
    right = (x0 + int(w * 0.70), y0 + 135, x1 - 35, y1 - 90)
    for card, title in [(left, "1. scored ring strip"), (mid, "2. close side tab"), (right, "3. glue edge bands")]:
        draw.rounded_rectangle(card, radius=18, fill=PAPER, outline=(214, 222, 232, 255), width=3)
        draw.text((card[0] + 20, card[1] + 18), title, font=FONT_SMALL, fill=INK)

    # Flat strip.
    r = (left[0] + 45, left[1] + 140, left[2] - 45, left[1] + 270)
    rect(draw, r, (238, 223, 205, 255), CUT, 3)
    step = (r[2] - r[0]) / 12
    for i in range(1, 12):
        xx = int(r[0] + i * step)
        dashed(draw, (xx, r[1]), (xx, r[3]), width=2)
    dashed(draw, (r[0], r[1] + 18), (r[2], r[1] + 18), fill=GREEN, width=2)
    dashed(draw, (r[0], r[3] - 18), (r[2], r[3] - 18), fill=GREEN, width=2)
    draw.polygon([(r[2], r[1] + 20), (r[2] + 42, r[1] + 36), (r[2] + 42, r[3] - 36), (r[2], r[3] - 20)], fill=TAB_FILL, outline=BLUE)
    draw.text((left[0] + 35, left[3] - 75), "vertical dashed scores make facets; side tab closes the cylinder.", font=FONT_TINY, fill=MUTED)

    arrow(draw, (left[2] + 10, (left[1] + left[3]) // 2), (mid[0] - 12, (mid[1] + mid[3]) // 2), fill=RED, width=4)

    # Cylinder view.
    cx = (mid[0] + mid[2]) // 2
    top_y = mid[1] + 145
    bot_y = mid[3] - 135
    rx = max(85, (mid[2] - mid[0]) // 3)
    draw.ellipse((cx - rx, top_y - 34, cx + rx, top_y + 34), fill=(238, 223, 205, 255), outline=CUT, width=4)
    draw.rectangle((cx - rx, top_y, cx + rx, bot_y), fill=(238, 223, 205, 255), outline=CUT, width=4)
    draw.arc((cx - rx, bot_y - 34, cx + rx, bot_y + 34), 0, 180, fill=CUT, width=4)
    draw.line((cx + rx - 28, top_y + 8, cx + rx - 28, bot_y - 8), fill=BLUE, width=5)
    draw.text((mid[0] + 22, bot_y + 48), "blue seam = closed side tab", font=FONT_TINY, fill=BLUE)

    arrow(draw, (mid[2] + 10, (mid[1] + mid[3]) // 2), (right[0] - 12, (right[1] + right[3]) // 2), fill=RED, width=4)

    draw_stack_connection_mechanism(draw, right, compact=True)


def draw_stack_connection_mechanism(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], *, compact: bool = False) -> None:
    x0, y0, x1, y1 = box
    if not compact:
        draw.rounded_rectangle(box, radius=22, fill=(252, 253, 255, 255), outline=(205, 214, 226, 255), width=3)
        draw.text((x0 + 30, y0 + 26), "How modules attach: glued stack, not loose stacking", font=FONT_H2, fill=INK)
    cx = (x0 + x1) // 2
    base_y = y1 - 80
    scale = max(0.75, min(1.25, (x1 - x0) / 560))
    levels = [
        ("M5 A5 roof", ROOF, int(230 * scale), int(65 * scale)),
        ("M4 A4 ring", WOOD_LIGHT, int(175 * scale), int(70 * scale)),
        ("M3 A3 roof", ROOF, int(285 * scale), int(78 * scale)),
        ("M2 A2 ring", WOOD_LIGHT, int(245 * scale), int(110 * scale)),
        ("M1 S1 deck", STONE, int(320 * scale), int(34 * scale)),
    ]
    y = y0 + (90 if compact else 125)
    for idx, (name, color, width, height) in enumerate(levels):
        if "roof" in name:
            pts = [(cx - width // 2, y + height), (cx + width // 2, y + height), (cx + int(width * 0.28), y), (cx - int(width * 0.28), y)]
            polygon(draw, pts, fill=color, outline=CUT, width=3)
        elif "deck" in name:
            draw.ellipse((cx - width // 2, y, cx + width // 2, y + height), fill=color, outline=CUT, width=3)
        else:
            draw.rectangle((cx - width // 2, y, cx + width // 2, y + height), fill=color, outline=CUT, width=3)
            for xx in range(cx - width // 2 + 18, cx + width // 2 - 10, max(18, int(25 * scale))):
                draw.line((xx, y + 6, xx, y + height - 6), fill=WOOD_DARK, width=2)
        draw.text((x0 + 20, y + max(0, height // 2 - 11)), name, font=FONT_TINY if compact else FONT_SMALL, fill=INK)
        if idx < len(levels) - 1:
            glue_y = y + height + 8
            draw.line((cx - int(width * 0.42), glue_y, cx + int(width * 0.42), glue_y), fill=RED, width=4)
            draw.text((cx + int(width * 0.42) + 10, glue_y - 11), "glue band", font=FONT_TINY, fill=RED)
        y += height + int(32 * scale)
    draw.text((x0 + 20, y1 - 48), "Assembly is glued: align center marks, press edge bands/tabs, let each layer dry.", font=FONT_TINY if compact else FONT_SMALL, fill=RED)


def make_mechanism_diagrams(output_dir: Path) -> dict[str, Path]:
    roof = Image.new("RGBA", (2400, 1100), (246, 248, 251, 255))
    d = ImageDraw.Draw(roof)
    d.text((60, 40), "3D Roof Mechanism", font=FONT_H1, fill=INK)
    d.text((60, 95), "Roof sectors are not flat decoration. They close into a faceted conical-frustum shell around support rings.", font=FONT_BODY, fill=MUTED)
    draw_roof_sector_3d_mechanism(d, (70, 160, 2330, 1020), code="A3/A5", support="S2/S3", module="M3/M5 roof module")
    roof_path = output_dir / "roof_sector_3d_mechanism.png"
    roof.convert("RGB").save(roof_path, quality=95)

    ring = Image.new("RGBA", (2400, 1100), (246, 248, 251, 255))
    d = ImageDraw.Draw(ring)
    d.text((60, 40), "Ring and Module Connection Mechanism", font=FONT_H1, fill=INK)
    d.text((60, 95), "The pavilion is a glued vertical stack: ring cylinders are closed with side tabs, then edge bands/tabs bond modules together.", font=FONT_BODY, fill=MUTED)
    draw_ring_connection_mechanism(d, (70, 160, 2330, 1020), ring_code="A2/A4")
    ring_path = output_dir / "ring_module_connection_mechanism.png"
    ring.convert("RGB").save(ring_path, quality=95)
    return {"roof": roof_path, "ring_connection": ring_path}


def make_sheet_flow_diagrams(output_dir: Path) -> dict[str, Path]:
    flow_map = Image.new("RGBA", (2400, 1180), (246, 248, 251, 255))
    d = ImageDraw.Draw(flow_map)
    d.text((60, 40), "Sheet 1-5 to Buildable Subassemblies", font=FONT_H1, fill=INK)
    d.text((60, 95), "The key clarification: some visible modules are made from two different sheets, because support parts live on Sheet 5.", font=FONT_BODY, fill=MUTED)
    draw_sheet_flow_map(d, (70, 160, 2330, 1120))
    flow_map_path = output_dir / "sheet_to_subassembly_map.png"
    flow_map.convert("RGB").save(flow_map_path, quality=95)

    modules = Image.new("RGBA", (2400, 1250), (246, 248, 251, 255))
    d = ImageDraw.Draw(modules)
    d.text((60, 40), "M1-M6 Intermediate Module Build Flow", font=FONT_H1, fill=INK)
    d.text((60, 95), "Build these six modules first; final assembly becomes stacking modules instead of guessing from five separate sheets.", font=FONT_BODY, fill=MUTED)
    draw_subassembly_flow(d, (70, 160, 2330, 1160))
    modules_path = output_dir / "subassembly_build_flow.png"
    modules.convert("RGB").save(modules_path, quality=95)
    return {"sheet_map": flow_map_path, "module_flow": modules_path}


def make_print_pages(spec: dict[str, Any], output_dir: Path) -> list[Path]:
    glue = GlueNumbers()
    pages: list[Image.Image] = []
    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 1 - Deck and Colonnade Rings", 1, "Build the lower deck and both cylindrical rings first.")
    d.ellipse((250, 420, 2100, 1160), fill=STONE, outline=CUT, width=5)
    part_label(d, 300, 470, "S1", "circular display base / deck", RED)
    draw_ring_strip(d, A2_STRIP_RECT, "A2", "lower 24-facet colonnade ring shell", glue, panels=24, columns=True)
    draw_ring_strip(d, A4_STRIP_RECT, "A4", "upper 16-facet colonnade ring shell", glue, panels=16, columns=True)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 2 - Lower Roof Frustum Sectors", 2, "A3 uses 24 trapezoid sectors; keep sequence numbers in order.")
    draw_roof_sector_sheet(d, 170, 420, "A3", "lower conical roof frustum panels x24", glue, count=24, h=360, inner_w=A3_INNER_W, outer_w=A3_OUTER_W)
    d.text((170, 2160), "Fit rule: outer edges match A2 ring; inner edges match S2/A4 landing within rounding tolerance.", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 3 - Upper Roof Cap Sectors", 3, "A5 is smaller but assembled the same way as A3.")
    draw_roof_sector_sheet(d, 210, 420, "A5", "upper conical roof cap panels x24", glue, count=24, h=285, inner_w=A5_INNER_W, outer_w=A5_OUTER_W)
    d.text((210, 1950), "Fit rule: outer edges match A4 ring; inner edges match S3 collar. Pre-curve before applying glue.", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 4 - Columns, Railings and Roof Ribs", 4, "Visual detail is applied after the structure is stable.")
    draw_applique_strip(d, (180, 370, 2140, 530), "B1", "lower columns applique x24", glue, kind="columns")
    draw_applique_strip(d, (180, 720, 2140, 880), "B2", "lower railing applique", glue, kind="railing")
    draw_applique_strip(d, (180, 1070, 1720, 1215), "B3", "upper railing applique", glue, kind="railing")
    draw_applique_strip(d, (180, 1450, 2140, 1595), "B4", "lower roof rib overlay strips", glue, kind="roof_rib")
    draw_applique_strip(d, (180, 1810, 1720, 1945), "B5", "upper roof rib overlay strips", glue, kind="roof_rib")
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 5 - Internal Supports and Alignment", 5, "These parts are hidden but determine whether the pavilion stands.")
    draw_support_sheet(d, 810, 980)
    for i, y in enumerate([1750, 1940, 2130], start=1):
        rect(d, (260, y, 1620, y + 92), (246, 248, 250, 255), STONE_DARK, 3)
        dashed(d, (360, y + 46), (1520, y + 46), width=2)
        part_label(d, 275, y + 16, f"S4-{i}", "center spacer post strip", RED)
    d.text((260, 2420), "Fold legend: solid black = cut, dashed gray = score/fold, red/blue dots = matching glue markers.", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    paths = []
    for idx, page in enumerate(pages, start=1):
        path = output_dir / f"print_sheet_{idx:02d}.png"
        page.convert("RGB").save(path, quality=95)
        paths.append(path)
    make_pdf(paths, output_dir / "printable_net_circular_pavilion_rag.pdf")
    return paths


def make_proxy_preview(output_dir: Path) -> Path:
    img = Image.new("RGBA", (1600, 1250), (246, 248, 251, 255))
    d = ImageDraw.Draw(img)
    d.text((55, 35), "Assembled proxy - circular pavilion", font=FONT_H1, fill=INK)
    mini = Image.new("RGBA", (1700, 2100), PAPER)
    draw_pavilion_shape(mini, stage=7)
    crop = mini.crop((60, 250, 1640, 1810))
    thumb = ImageOps.contain(crop.convert("RGB"), (1200, 950), Image.Resampling.LANCZOS)
    img.alpha_composite(thumb.convert("RGBA"), (210, 160))
    d.text((60, 1180), "Proxy: circular deck + 24-facet lower colonnade + lower roof frustum + 16-facet upper colonnade + upper roof cap.", font=FONT_BODY, fill=MUTED)
    out = output_dir / "circular_pavilion_assembled_proxy_preview.png"
    img.convert("RGB").save(out, quality=95)
    return out


def make_step_diagrams(output_dir: Path) -> list[Path]:
    paths = []
    names = [
        ("01", "Sort Sheet 1-5 into modules M1-M6", 0),
        ("02", "Build S1 circular deck and alignment footprint", 1),
        ("03", "Wrap A2 lower colonnade ring and add railings", 2),
        ("04", "Close A3 lower roof sectors over S2 ring", 3),
        ("05", "Add A4 upper colonnade ring", 4),
        ("06", "Close A5 upper roof over S3 ring and S4 spacer", 5),
        ("07", "Apply B roof ribs, columns and railing details", 7),
        ("08", "Final front/top fit check", 8),
    ]
    for idx, title, stage in names:
        img = Image.new("RGBA", (1280, 900), (246, 248, 251, 255))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((30, 30, 1250, 870), radius=24, fill=PAPER, outline=(205, 214, 226, 255), width=3)
        d.text((65, 62), f"Step {idx} - {title}", font=FONT_H2, fill=INK)
        draw_sheet_use_badge(d, int(idx) - 1, (760, 54, 1215, 125))
        if stage == 0:
            draw_subassembly_flow(d, (80, 150, 1200, 825))
        elif stage == 8:
            front = Image.new("RGBA", (1700, 2100), PAPER)
            draw_pavilion_shape(front, stage=7)
            crop = front.crop((80, 260, 1620, 1810))
            thumb = ImageOps.contain(crop.convert("RGB"), (640, 620), Image.Resampling.LANCZOS)
            img.paste(thumb, (110, 170))
            draw_top_fit(d, (810, 185, 1200, 660))
            d.text((820, 690), "top view: 24 lower facets + 16 upper facets + support rings", font=FONT_SMALL, fill=MUTED)
        elif stage == 2:
            draw_ring_connection_mechanism(d, (80, 150, 1200, 825), ring_code="A2")
        elif stage == 3:
            draw_roof_sector_3d_mechanism(d, (80, 150, 1200, 825), code="A3", support="S2", module="M3 lower roof module")
        elif stage == 4:
            draw_stack_connection_mechanism(d, (130, 150, 1150, 825))
        elif stage == 5:
            draw_roof_sector_3d_mechanism(d, (80, 150, 1200, 825), code="A5", support="S3 + S4", module="M5 upper roof module")
        else:
            front = Image.new("RGBA", (1700, 2100), PAPER)
            draw_pavilion_shape(front, stage=stage)
            crop = front.crop((80, 260, 1620, 1810))
            thumb = ImageOps.contain(crop.convert("RGB"), (860, 660), Image.Resampling.LANCZOS)
            img.paste(thumb, (210, 165))
        paths.append(output_dir / f"assembly_step_{idx}.png")
        img.convert("RGB").save(paths[-1], quality=95)
    return paths


def draw_top_fit(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=18, fill=(252, 253, 255, 255), outline=(205, 214, 226, 255), width=3)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    for r, color in [(165, CUT), (110, RED), (72, BLUE), (38, GREEN)]:
        pts = [(int(cx + math.cos(2 * math.pi * i / 24) * r), int(cy + math.sin(2 * math.pi * i / 24) * r)) for i in range(24)]
        line(draw, pts + [pts[0]], fill=color, width=3)
    for i in range(24):
        a = 2 * math.pi * i / 24
        draw.line((cx, cy, cx + int(math.cos(a) * 165), cy + int(math.sin(a) * 165)), fill=(80, 80, 80, 70), width=1)


# ---------------------------------------------------------------------------
# Instruction sheets
# ---------------------------------------------------------------------------

def make_instruction_pages(spec: dict[str, Any], output_dir: Path, step_paths: list[Path], flow_paths: dict[str, Path], mechanism_paths: dict[str, Path]) -> list[Path]:
    structural = Image.open(output_dir / "circular_pavilion_structural_sketch.png").convert("RGB")
    numbered = Image.open(output_dir / "circular_pavilion_numbered_parts_sketch.png").convert("RGB")
    three = Image.open(output_dir / "circular_pavilion_three_view_planning_sketch.png").convert("RGB")
    proxy = Image.open(output_dir / "circular_pavilion_assembled_proxy_preview.png").convert("RGB")
    sheet_map = Image.open(flow_paths["sheet_map"]).convert("RGB")
    module_flow = Image.open(flow_paths["module_flow"]).convert("RGB")
    roof_mechanism = Image.open(mechanism_paths["roof"]).convert("RGB")
    ring_mechanism = Image.open(mechanism_paths["ring_connection"]).convert("RGB")
    pages: list[Image.Image] = []

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 1 - Visual Design Basis", 6, "Every instruction page includes diagrams; no text-only assembly.")
    paste_fit(p, structural, (130, 250, 1000, 1700))
    paste_fit(p, proxy, (1120, 250, 2320, 1320))
    d.text((1120, 1400), "What the structure must preserve", font=FONT_H2, fill=INK)
    for i, text in enumerate(spec["official_style_rules_applied"]):
        d.text((1120, 1460 + i * 46), f"- {text}", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 2 - RAG References Used", 7, "Retrieved official papercraft knowledge for round/stacked roofs and colonnades.")
    y = 250
    for i, ref in enumerate(spec["rag_references"][:6], start=1):
        box = (150, y, 2320, y + 290)
        d.rounded_rectangle(box, radius=18, outline=(215, 223, 235, 255), width=3, fill=(250, 252, 255, 255))
        marker(d, box[0] + 35, box[1] + 42, str(i))
        d.text((box[0] + 80, box[1] + 25), f"{ref['contents_id']} - {ref['title']}", font=FONT_H2, fill=INK)
        d.text((box[0] + 80, box[1] + 75), f"{ref['classification']} / reranked score: {ref['score']}", font=FONT_BODY, fill=MUTED)
        d.text((box[0] + 80, box[1] + 118), "Reuse: " + ", ".join(ref.get("reuse", [])[:8]), font=FONT_BODY, fill=INK)
        patterns = ", ".join(ref.get("learned_patterns", [])[:4]) or "round/stacked roof case-level rule"
        d.text((box[0] + 80, box[1] + 160), "Patterns: " + patterns, font=FONT_BODY, fill=MUTED)
        y += 330
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 3 - Sheet to Subassembly Map", 8, "First sort Sheet 1-5 into buildable modules; do not assemble by page order only.")
    paste_fit(p, sheet_map, (115, 245, 2360, 1370))
    paste_fit(p, module_flow, (115, 1465, 2360, 2710))
    d.rounded_rectangle((135, 2765, 2340, 2865), radius=18, fill=(244, 250, 247, 255), outline=GREEN, width=3)
    d.text((165, 2795), "Main rule: Sheet 5 is hidden support, not decoration. It must be inserted while forming the Sheet 2 and Sheet 3 roof modules.", font=FONT_BODY, fill=INK)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 4 - How Flat Parts Become 3D", 9, "Roof sectors and rings are glued into 3D shells before final stacking.")
    paste_fit(p, roof_mechanism, (115, 245, 2360, 1380))
    paste_fit(p, ring_mechanism, (115, 1485, 2360, 2695))
    d.rounded_rectangle((135, 2765, 2340, 2865), radius=18, fill=(255, 248, 239, 255), outline=(224, 173, 99, 255), width=3)
    d.text((165, 2795), "Answer: yes, it is a 3D house/pavilion. It is glued: side tabs close shells; edge bands/tabs bond roof, ring and deck modules.", font=FONT_BODY, fill=INK)
    pages.append(p)

    for page_idx, chunk in enumerate([step_paths[:4], step_paths[4:]], start=5):
        p = Image.new("RGBA", PAGE, PAPER)
        d = ImageDraw.Draw(p)
        draw_header(d, f"Instructions {page_idx} - Image Assembly Steps", 5 + page_idx, "Follow the numbered visual cards from printed parts to final fit check.")
        positions = [(120, 250), (1270, 250), (120, 1500), (1270, 1500)]
        for path, pos in zip(chunk, positions):
            im = Image.open(path).convert("RGB")
            thumb = ImageOps.contain(im, (1020, 1020), Image.Resampling.LANCZOS)
            p.paste(thumb, pos)
        pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 7 - Part Inventory and Checks", 12, "Use this as a checklist during physical build validation.")
    paste_fit(p, numbered, (130, 250, 1120, 1780))
    paste_fit(p, three, (1240, 250, 2320, 1050))
    groups: dict[str, list[dict[str, Any]]] = {}
    for part in spec["parts"]:
        groups.setdefault(part["layer"], []).append(part)
    y = 1120
    for layer, parts in groups.items():
        d.text((1240, y), layer, font=FONT_H2, fill=RED)
        y += 48
        for part in parts:
            d.text((1265, y), f"{part['code']}  {part['name']}", font=FONT_BODY, fill=INK)
            y += 38
        y += 24
    d.text((1240, 2760), "Physical validation targets: roof sag, 24-sector seam closure, column-ring verticality, and railing/rib alignment.", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    paths = []
    for idx, page in enumerate(pages, start=1):
        path = output_dir / f"instruction_page_{idx:02d}.png"
        page.convert("RGB").save(path, quality=95)
        paths.append(path)
    make_pdf(paths, output_dir / "assembly_instructions_circular_pavilion_rag.pdf")
    return paths


def make_fit_check(name: str, measured: float, target: float) -> dict[str, Any]:
    error_pct = (measured - target) / target * 100 if target else 0.0
    return {
        "name": name,
        "a": round(measured, 2),
        "b": round(target, 2),
        "error_pct": round(error_pct, 3),
        "status": "pass" if abs(error_pct) <= FIT_TOLERANCE_PCT else "fail",
    }


# ---------------------------------------------------------------------------
# Simulation / QA
# ---------------------------------------------------------------------------

def calculate_fit_metrics() -> dict[str, Any]:
    lower_outer = A3_OUTER_W * ROOF_SECTOR_COUNT
    lower_inner = A3_INNER_W * ROOF_SECTOR_COUNT
    upper_outer = A5_OUTER_W * ROOF_SECTOR_COUNT
    upper_inner = A5_INNER_W * ROOF_SECTOR_COUNT
    s2_circ = 2 * math.pi * S2_RADIUS
    s3_circ = 2 * math.pi * S3_RADIUS
    checks = [
        make_fit_check("A3 outer lip -> A2 lower ring", lower_outer, A2_CIRCUMFERENCE),
        make_fit_check("A3 inner lip -> A4/S2 landing", lower_inner, A4_CIRCUMFERENCE),
        make_fit_check("A5 outer lip -> A4 upper ring", upper_outer, A4_CIRCUMFERENCE),
        make_fit_check("S2 support circumference -> A3 inner lip", s2_circ, lower_inner),
        make_fit_check("S3 support circumference -> A5 inner lip", s3_circ, upper_inner),
    ]
    return {
        "lower_roof_sector_count": 24,
        "upper_roof_sector_count": 24,
        "lower_roof_outer_circ_px": lower_outer,
        "lower_roof_inner_circ_px": lower_inner,
        "upper_roof_outer_circ_px": upper_outer,
        "upper_roof_inner_circ_px": upper_inner,
        "a2_ring_circ_px": A2_CIRCUMFERENCE,
        "a4_ring_circ_px": A4_CIRCUMFERENCE,
        "s2_support_circ_px": round(s2_circ, 2),
        "s3_support_circ_px": round(s3_circ, 2),
        "fit_checks": checks,
        "max_abs_error_pct": max(abs(check["error_pct"]) for check in checks),
        "simulated_closure": "pass" if all(check["status"] == "pass" for check in checks) else "fail",
        "notes": [
            "Roof sectors form faceted conical frustums, not smooth circular cones.",
            "A4 has 16 facets while A3/A5 use 24 sectors; connection uses a continuous glue band, not one-to-one tabs.",
            "Physical validation is still needed for paper thickness, tab overlap and roof sag.",
        ],
    }


def make_reassembly_sheet(image_path: Path, output_dir: Path, step_paths: list[Path]) -> dict[str, Path]:
    metrics = calculate_fit_metrics()
    sheet = Image.new("RGB", (2400, 2400), (246, 248, 251))
    d = ImageDraw.Draw(sheet)
    d.text((60, 40), "Circular Pavilion - Simulated Reassembly From Printed Parts", font=FONT_H1, fill=INK)
    d.text((60, 94), "Simulation starts by sorting Sheet 1-5 into intermediate modules, then folds rings/roof sectors into the final pavilion.", font=FONT_BODY, fill=MUTED)
    flow = Image.open(output_dir / "sheet_to_subassembly_map.png").convert("RGB")
    paste_fit(sheet, flow, (70, 150, 2330, 850))
    positions = [(70, 900), (660, 900), (1250, 900), (1840, 900), (70, 1560), (660, 1560), (1250, 1560), (1840, 1560)]
    for path, pos in zip(step_paths, positions):
        im = Image.open(path).convert("RGB")
        thumb = ImageOps.contain(im, (520, 520), Image.Resampling.LANCZOS)
        sheet.paste(thumb, pos)
        d.text((pos[0], pos[1] + thumb.height + 15), path.stem, font=FONT_SMALL, fill=MUTED)
    d.rounded_rectangle((70, 2285, 2320, 2378), radius=18, fill=PAPER, outline=(214, 222, 232, 255), width=3)
    d.text((100, 2317), f"closure: {metrics['simulated_closure']} | lower sectors: 24 | upper sectors: 24 | max geometric error: {metrics['max_abs_error_pct']:.2f}%", font=FONT_BODY, fill=GREEN if metrics["simulated_closure"] == "pass" else RED)
    out = output_dir / "circular_pavilion_simulated_reassembly_contact_sheet.png"
    sheet.save(out, quality=95)
    metrics_path = output_dir / "circular_pavilion_reassembly_metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"contact_sheet": out, "metrics": metrics_path}


def make_contact_sheet(output_dir: Path) -> Path:
    sheet = Image.new("RGB", (2400, 1600), (246, 248, 251))
    d = ImageDraw.Draw(sheet)
    d.text((60, 40), "Circular pavilion sketch-RAG papercraft pack", font=FONT_H1, fill=INK)
    items = [
        ("source", output_dir / "source_image_thumb.png"),
        ("structural sketch", output_dir / "circular_pavilion_structural_sketch.png"),
        ("assembled proxy", output_dir / "circular_pavilion_assembled_proxy_preview.png"),
        ("sheet-module map", output_dir / "sheet_to_subassembly_map.png"),
        ("3D mechanism", output_dir / "roof_sector_3d_mechanism.png"),
        ("instructions", output_dir / "instruction_page_04.png"),
    ]
    positions = [(70, 145), (840, 145), (1610, 145), (70, 855), (840, 855), (1610, 855)]
    for (name, path), pos in zip(items, positions):
        im = Image.open(path).convert("RGB")
        thumb = ImageOps.contain(im, (690, 610), Image.Resampling.LANCZOS)
        sheet.paste(thumb, pos)
        d.text((pos[0], pos[1] + 625), name, font=FONT_BODY, fill=INK)
    out = output_dir / "circular_pavilion_rag_overview_contact_sheet.png"
    sheet.save(out, quality=95)
    return out


def video_stage_frame(stage_idx: int, output_dir: Path, image_path: Path, frame_no: int, total: int) -> Image.Image:
    frame = Image.new("RGB", VIDEO_SIZE, (246, 248, 251))
    d = ImageDraw.Draw(frame)
    d.text((60, 34), "Circular pavilion - simulated paper reassembly", font=FONT_H1, fill=INK)
    d.text((60, 88), "Starts from Sheet 1-5 printed parts, sorts them into modules, then folds modules into the final pavilion.", font=FONT_BODY, fill=MUTED)
    steps = [
        "1. sheet map",
        "2. Sheet 1 base",
        "3. Sheet 1+4 ring",
        "4. Sheet 2+5 roof",
        "5. upper ring",
        "6. Sheet 3+5 roof",
        "7. Sheet 4 details",
        "8. final check",
    ]
    d.rounded_rectangle((40, 160, 330, 570), radius=18, fill=PAPER, outline=(214, 222, 232, 255), width=3)
    d.text((64, 188), "Timeline", font=FONT_H2, fill=INK)
    yy = 248
    for i, step in enumerate(steps):
        fill = (255, 239, 241) if i == stage_idx else (248, 250, 253)
        color = RED if i == stage_idx else INK
        d.rounded_rectangle((65, yy - 7, 300, yy + 31), radius=10, fill=fill)
        d.text((82, yy), step, font=FONT_SMALL, fill=color)
        yy += 40
    metrics = calculate_fit_metrics()
    d.rounded_rectangle((40, 600, 330, 790), radius=18, fill=PAPER, outline=(214, 222, 232, 255), width=3)
    d.text((64, 626), "Fit checks", font=FONT_H2, fill=INK)
    d.text((64, 680), f"closure: {metrics['simulated_closure']}", font=FONT_SMALL, fill=GREEN)
    d.text((64, 720), "lower/upper: 24 sectors", font=FONT_SMALL, fill=MUTED)
    d.text((64, 758), f"max error: {metrics['max_abs_error_pct']:.2f}%", font=FONT_SMALL, fill=GREEN if metrics["simulated_closure"] == "pass" else RED)
    panel = (380, 155, 1840, 930)
    d.rounded_rectangle(panel, radius=22, fill=PAPER, outline=(205, 214, 226), width=3)
    if stage_idx == 0:
        draw_sheet_flow_map(d, (410, 210, 1810, 895))
        d.text((420, 178), "Stage 1: first sort print sheets into subassemblies", font=FONT_H2, fill=INK)
    elif stage_idx == 2:
        draw_ring_connection_mechanism(d, (410, 210, 1810, 895), ring_code="A2")
        d.text((420, 178), "Stage 3: wrap the scored strip into a glued ring cylinder", font=FONT_H2, fill=INK)
    elif stage_idx == 3:
        draw_roof_sector_3d_mechanism(d, (410, 210, 1810, 895), code="A3", support="S2", module="M3 lower roof module")
        d.text((420, 178), "Stage 4: close roof sectors into a 3D frustum", font=FONT_H2, fill=INK)
    elif stage_idx == 4:
        draw_stack_connection_mechanism(d, (500, 215, 1725, 895))
        d.text((420, 178), "Stage 5: glue rings and roof modules into a vertical stack", font=FONT_H2, fill=INK)
    elif stage_idx == 5:
        draw_roof_sector_3d_mechanism(d, (410, 210, 1810, 895), code="A5", support="S3 + S4", module="M5 upper roof module")
        d.text((420, 178), "Stage 6: build the upper roof the same way, with spacer support", font=FONT_H2, fill=INK)
    else:
        stage_map = [0, 1, 2, 3, 4, 5, 7, 7]
        sim = Image.new("RGBA", (1700, 2100), PAPER)
        draw_pavilion_shape(sim, stage=stage_map[stage_idx])
        crop = sim.crop((70, 260, 1640, 1810))
        thumb = ImageOps.contain(crop.convert("RGB"), (960, 650), Image.Resampling.LANCZOS)
        frame.paste(thumb, (555, 215))
        d.text((420, 188), f"Stage {stage_idx + 1}: {steps[stage_idx]}", font=FONT_H2, fill=INK)
        if stage_idx == 7:
            draw_top_fit(d, (1390, 300, 1780, 690))
    draw_sheet_use_badge(d, stage_idx, (380, 950, 1840, 1026))
    d.rounded_rectangle((60, 1038, 1860, 1052), radius=7, fill=(224, 230, 238))
    d.rounded_rectangle((60, 1038, 60 + int(1800 * frame_no / max(1, total - 1)), 1052), radius=7, fill=RED)
    return frame


def make_video(image_path: Path, output_dir: Path, seconds: float = 16.0) -> Path:
    frames_dir = output_dir / "video_frames"
    ensure_dir(frames_dir)
    total_frames = int(seconds * FPS)
    tmp_avi = Path("/tmp") / f"circular_pavilion_reassembly_{os.getpid()}.avi"
    final_avi = output_dir / "circular_pavilion_simulated_reassembly_video.avi"
    final_mp4 = output_dir / "circular_pavilion_simulated_reassembly_video.mp4"
    writer = cv2.VideoWriter(str(tmp_avi), cv2.VideoWriter_fourcc(*"MJPG"), FPS, VIDEO_SIZE)
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter could not open AVI output")
    sample_paths = []
    sample_indices = {min(total_frames - 1, int(total_frames * stage / 8)) for stage in range(8)}
    sample_indices.add(total_frames - 1)
    for i in range(total_frames):
        stage = min(7, int(i / total_frames * 8))
        frame = video_stage_frame(stage, output_dir, image_path, i, total_frames)
        if i in sample_indices:
            sp = frames_dir / f"sample_{i:04d}.png"
            frame.save(sp, quality=95)
            sample_paths.append(sp)
        writer.write(cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR))
    writer.release()
    shutil.copyfile(tmp_avi, final_avi)
    converted = None
    avconvert = Path("/usr/bin/avconvert")
    if avconvert.exists():
        tmp_mp4 = Path("/tmp") / f"circular_pavilion_reassembly_{os.getpid()}.mp4"
        result = subprocess.run([str(avconvert), "--source", str(tmp_avi), "--preset", "PresetHighestQuality", "--output", str(tmp_mp4), "--replace"], text=True, capture_output=True)
        if result.returncode == 0 and tmp_mp4.exists() and tmp_mp4.stat().st_size > 1000:
            shutil.copyfile(tmp_mp4, final_mp4)
            converted = final_mp4
    contact = Image.new("RGB", (1920, 1680), (246, 248, 251))
    d = ImageDraw.Draw(contact)
    d.text((60, 38), "Video QA - key frames", font=FONT_H1, fill=INK)
    positions = [(60 + (i % 3) * 620, 130 + (i // 3) * 500) for i in range(9)]
    for p, pos in zip(sample_paths, positions):
        im = Image.open(p).convert("RGB")
        thumb = ImageOps.contain(im, (560, 390), Image.Resampling.LANCZOS)
        contact.paste(thumb, pos)
        d.text((pos[0], pos[1] + thumb.height + 12), p.name, font=FONT_SMALL, fill=MUTED)
    contact_path = output_dir / "circular_pavilion_reassembly_video_contact_sheet.png"
    contact.save(contact_path, quality=95)
    summary = {
        "video": str(converted or final_avi),
        "mp4": str(converted) if converted else None,
        "avi": str(final_avi),
        "fps": FPS,
        "frames": total_frames,
        "seconds": round(total_frames / FPS, 2),
        "sample_contact_sheet": str(contact_path),
        "samples": [str(p) for p in sample_paths],
    }
    (output_dir / "circular_pavilion_reassembly_video_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return converted or final_avi


def export_glb(output_dir: Path) -> Path | None:
    try:
        import numpy as np
        import trimesh
    except Exception:
        return None

    def frustum(radius_bottom: float, radius_top: float, height: float, z: float, sections: int, color) -> Any:
        vertices = []
        for zz, rr in [(z, radius_bottom), (z + height, radius_top)]:
            for i in range(sections):
                a = 2 * math.pi * i / sections
                vertices.append((math.cos(a) * rr, math.sin(a) * rr, zz))
        faces = []
        for i in range(sections):
            j = (i + 1) % sections
            faces.append((i, j, sections + j))
            faces.append((i, sections + j, sections + i))
        mesh = trimesh.Trimesh(vertices=np.array(vertices), faces=np.array(faces), process=False)
        mesh.visual.vertex_colors = color
        return mesh

    scene = trimesh.Scene()
    base = trimesh.creation.cylinder(radius=2.45, height=0.12, sections=48)
    base.visual.vertex_colors = STONE
    scene.add_geometry(base, node_name="S1_circular_deck")
    lower_ring = trimesh.creation.cylinder(radius=1.95, height=0.85, sections=24)
    lower_ring.apply_translation((0, 0, 0.55))
    lower_ring.visual.vertex_colors = (166, 123, 92, 120)
    scene.add_geometry(lower_ring, node_name="A2_lower_colonnade_ring")
    lower_roof = frustum(2.35, 1.2, 0.55, 1.35, 24, ROOF)
    scene.add_geometry(lower_roof, node_name="A3_lower_roof_frustum")
    upper_ring = trimesh.creation.cylinder(radius=1.05, height=0.55, sections=16)
    upper_ring.apply_translation((0, 0, 2.12))
    upper_ring.visual.vertex_colors = (166, 123, 92, 150)
    scene.add_geometry(upper_ring, node_name="A4_upper_colonnade_ring")
    upper_roof = frustum(1.35, 0.55, 0.42, 2.45, 24, ROOF)
    scene.add_geometry(upper_roof, node_name="A5_upper_roof_cap")
    out = output_dir / "circular_pavilion_proxy.glb"
    scene.export(out)
    return out


def write_report(output_dir: Path, spec: dict[str, Any], glb: Path | None, video: Path) -> None:
    metrics = calculate_fit_metrics()
    lines = [
        "# Circular pavilion sketch-RAG papercraft report",
        "",
        "## Method",
        "",
        "- Input image is converted into a circular pavilion structural sketch.",
        "- RAG is reranked toward Temple of Heaven / round roof / stacked colonnade official papercraft knowledge.",
        "- Instructions use visual step cards, and simulation starts from printed parts.",
        "- Geometry is constrained by ring circumferences; roof sectors are sized from the ring lengths instead of visual guesswork.",
        "",
        "## Geometry QA",
        "",
        f"- Simulated closure: {metrics['simulated_closure']}",
        f"- Max interface error: {metrics['max_abs_error_pct']:.3f}%",
        "",
        "| Interface | Measured | Target | Error | Status |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for check in metrics["fit_checks"]:
        lines.append(f"| {check['name']} | {check['a']} | {check['b']} | {check['error_pct']}% | {check['status']} |")
    lines += [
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
        "- printable_net_circular_pavilion_rag.pdf",
        "- assembly_instructions_circular_pavilion_rag.pdf",
        "- sheet_to_subassembly_map.png",
        "- subassembly_build_flow.png",
        "- roof_sector_3d_mechanism.png",
        "- ring_module_connection_mechanism.png",
        "- rendered_pdf_qa_contact_sheet.png",
        "- circular_pavilion_reassembly_video_contact_sheet.png",
        "- circular_pavilion_simulated_reassembly_video.mp4",
        "- circular_pavilion_simulated_reassembly_contact_sheet.png",
        "- circular_pavilion_proxy.glb" if glb else "- GLB export unavailable",
        "",
        "## Risk",
        "",
        "- The roofs are faceted conical frustums and need physical testing for sag.",
        "- Columns and railings are applique layers, so visual density is easier than structural accuracy.",
        "- Real paper thickness may require larger tabs around the roof sector seams.",
    ]
    (output_dir / "circular_pavilion_rag_report.md").write_text("\n".join(lines), encoding="utf-8")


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
    (args.output_dir / "design_spec_circular_pavilion_rag.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print_pages = make_print_pages(spec, args.output_dir)
    make_proxy_preview(args.output_dir)
    flow_paths = make_sheet_flow_diagrams(args.output_dir)
    mechanism_paths = make_mechanism_diagrams(args.output_dir)
    step_paths = make_step_diagrams(args.output_dir)
    instruction_pages = make_instruction_pages(spec, args.output_dir, step_paths, flow_paths, mechanism_paths)
    reassembly = make_reassembly_sheet(args.image, args.output_dir, step_paths)
    overview = make_contact_sheet(args.output_dir)
    rendered = []
    rendered += render_pdf(args.output_dir / "printable_net_circular_pavilion_rag.pdf", args.output_dir / "rendered_pdf_checks", max_pages=5)
    rendered += render_pdf(args.output_dir / "assembly_instructions_circular_pavilion_rag.pdf", args.output_dir / "rendered_pdf_checks", max_pages=7)
    qa = make_pdf_qa_contact(rendered, args.output_dir) if rendered else None
    video = make_video(args.image, args.output_dir)
    glb = export_glb(args.output_dir)
    write_report(args.output_dir, spec, glb, video)
    summary = {
        "status": "circular_pavilion_sketch_rag_papercraft_generated_needs_physical_validation",
        "output_dir": str(args.output_dir.resolve()),
        "print_pages": [str(p) for p in print_pages],
        "instruction_pages": [str(p) for p in instruction_pages],
        "sheet_flow_diagrams": {k: str(v) for k, v in flow_paths.items()},
        "mechanism_diagrams": {k: str(v) for k, v in mechanism_paths.items()},
        "step_diagrams": [str(p) for p in step_paths],
        "overview_contact_sheet": str(overview),
        "pdf_qa_contact_sheet": str(qa) if qa else None,
        "simulated_reassembly_contact_sheet": str(reassembly["contact_sheet"]),
        "video": str(video),
        "glb": str(glb) if glb else None,
        "top_rag_reference": spec["rag_references"][0] if spec["rag_references"] else None,
        "part_count": len(spec["parts"]),
        "fit_metrics": calculate_fit_metrics(),
    }
    (args.output_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
