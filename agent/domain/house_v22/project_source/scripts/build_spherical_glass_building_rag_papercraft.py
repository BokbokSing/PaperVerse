#!/usr/bin/env python3
"""Sketch + RAG papercraft generator for a spherical glass building."""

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


DEFAULT_IMAGE = Path("/var/folders/wz/ss9_lqfs4dq4dx4z8k6f7d9w0000gn/T/codex-clipboard-649f7603-e18e-4166-a17d-00ce19b21ec3.png")
DEFAULT_KB = ROOT / "outputs" / "papercraft_rag_kb_v1"
DEFAULT_OUTPUT = ROOT / "outputs" / "spherical_glass_building_rag_papercraft_v1"

FONT_H1 = font(46, True)
FONT_H2 = font(30, True)
FONT_BODY = font(22)
FONT_SMALL = font(17)
FONT_TINY = font(14)

BRONZE = (192, 151, 128, 255)
BRONZE_DARK = (113, 78, 66, 255)
BRONZE_LIGHT = (219, 193, 174, 255)
GLASS = (145, 178, 188, 255)
GLASS_DARK = (50, 62, 68, 255)
GLASS_LIGHT = (198, 223, 229, 255)
RED_BASE = (180, 47, 34, 255)
RED_BASE_DARK = (118, 37, 32, 255)
SHADOW = (64, 54, 50, 255)
TAB_FILL = (255, 247, 229, 255)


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


def ellipse_span(cx: int, cy: int, rx: int, ry: int, y: int) -> int:
    yn = (y - cy) / ry
    return int(rx * math.sqrt(max(0.0, 1.0 - yn * yn)))


def ellipse_mask(size: tuple[int, int], bbox: tuple[int, int, int, int]) -> Image.Image:
    mask = Image.new("L", size, 0)
    md = ImageDraw.Draw(mask)
    md.ellipse(bbox, fill=255)
    return mask


def draw_clipped_rect(
    img: Image.Image,
    bbox: tuple[int, int, int, int],
    fill: tuple[int, int, int, int],
    clip: Image.Image,
    outline: tuple[int, int, int, int] | None = None,
) -> None:
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    ld.rectangle(bbox, fill=fill)
    if outline:
        ld.rectangle(bbox, outline=outline, width=3)
    clipped = Image.new("RGBA", img.size, (0, 0, 0, 0))
    clipped.paste(layer, (0, 0), clip)
    img.alpha_composite(clipped)


def draw_sphere_texture(img: Image.Image, cx: int, cy: int, rx: int, ry: int, *, full_detail: bool = True) -> None:
    d = ImageDraw.Draw(img)
    sphere = (cx - rx, cy - ry, cx + rx, cy + ry)
    d.ellipse(sphere, fill=BRONZE, outline=CUT, width=6)
    mask = ellipse_mask(img.size, sphere)
    # Horizontal glass belts. These become separate applique strips in the net.
    for y0, y1, color in [
        (cy - int(ry * 0.60), cy - int(ry * 0.44), GLASS_LIGHT),
        (cy - int(ry * 0.17), cy - int(ry * 0.02), GLASS),
        (cy + int(ry * 0.23), cy + int(ry * 0.38), GLASS_DARK),
    ]:
        draw_clipped_rect(img, (cx - rx - 20, y0, cx + rx + 20, y1), color, mask, BRONZE_DARK)
        if full_detail:
            for x in range(cx - rx, cx + rx, 82):
                draw_clipped_rect(img, (x, y0 + 2, x + 3, y1 - 2), (38, 45, 52, 180), mask)
    # Latitude seams.
    for frac in [-0.78, -0.58, -0.40, -0.19, 0.0, 0.20, 0.40, 0.60, 0.78]:
        y = cy + int(ry * frac)
        span = ellipse_span(cx, cy, rx, ry, y)
        d.line((cx - span, y, cx + span, y), fill=BRONZE_DARK, width=4)
    # Meridian panel seams.
    for k in [-0.78, -0.55, -0.32, -0.12, 0.12, 0.32, 0.55, 0.78]:
        pts = []
        for i in range(65):
            yn = -0.96 + 1.92 * i / 64
            y = cy + int(yn * ry)
            span_scale = math.sqrt(max(0.0, 1.0 - yn * yn))
            x = cx + int(k * rx * span_scale)
            pts.append((x, y))
        line(d, pts, fill=(96, 78, 70, 170), width=3)
    if full_detail:
        # Diagonal triangular facade lines, strongest in lower half.
        for offset in range(-460, 600, 145):
            pts = []
            for i in range(60):
                y = cy - int(ry * 0.28) + i * int(ry * 0.95) // 60
                span = ellipse_span(cx, cy, rx, ry, y)
                x = cx - span + offset + int(i * 9.0)
                if cx - span <= x <= cx + span:
                    pts.append((x, y))
            if len(pts) > 1:
                line(d, pts, fill=(78, 55, 52, 150), width=3)
        for offset in range(-380, 700, 145):
            pts = []
            for i in range(60):
                y = cy - int(ry * 0.20) + i * int(ry * 0.85) // 60
                span = ellipse_span(cx, cy, rx, ry, y)
                x = cx + span + offset - int(i * 9.5)
                if cx - span <= x <= cx + span:
                    pts.append((x, y))
            if len(pts) > 1:
                line(d, pts, fill=(78, 55, 52, 135), width=3)
    d.ellipse(sphere, outline=CUT, width=6)


def draw_red_plinth(draw: ImageDraw.ImageDraw, cx: int, top_y: int, scale: float = 1.0) -> list[tuple[int, int]]:
    w = int(610 * scale)
    h = int(245 * scale)
    canopy_h = int(62 * scale)
    pts = [
        (cx - w // 2, top_y + canopy_h),
        (cx + w // 2, top_y + canopy_h),
        (cx + w // 2 + int(35 * scale), top_y + h),
        (cx - w // 2 - int(35 * scale), top_y + h),
    ]
    draw.polygon(pts, fill=RED_BASE, outline=CUT)
    draw.line(pts + [pts[0]], fill=CUT, width=max(3, int(4 * scale)))
    draw.rectangle((cx - w // 2 - int(60 * scale), top_y, cx + w // 2 + int(60 * scale), top_y + canopy_h), fill=(197, 78, 55, 255), outline=CUT, width=max(3, int(4 * scale)))
    for x in range(cx - w // 2 + 40, cx + w // 2, 90):
        draw.line((x, top_y + canopy_h + 12, x + 24, top_y + h - 18), fill=RED_BASE_DARK, width=max(2, int(3 * scale)))
    return pts


def draw_spherical_building_shape(img: Image.Image, *, numbered: bool = False) -> dict[str, Any]:
    d = ImageDraw.Draw(img)
    parts: dict[str, Any] = {}
    cx, cy, rx, ry = 850, 820, 520, 520
    draw_sphere_texture(img, cx, cy, rx, ry, full_detail=True)
    plinth = draw_red_plinth(d, cx, 1285)
    # Underside shadow ring.
    y = cy + int(ry * 0.78)
    span = ellipse_span(cx, cy, rx, ry, y)
    d.arc((cx - span, y - 40, cx + span, y + 58), start=0, end=180, fill=SHADOW, width=10)
    parts["A1 red plinth / entrance box"] = {"poly": plinth}
    parts["A2 upper sphere gore shell"] = {"poly": [(cx - rx, cy), (cx, cy - ry), (cx + rx, cy), (cx, cy - int(ry * 0.22))]}
    parts["A3 lower sphere gore shell"] = {"poly": [(cx - rx, cy), (cx, cy + ry), (cx + rx, cy), (cx, cy + int(ry * 0.25))]}
    parts["B1 upper glass window belt"] = {"poly": [(cx - 430, cy - 315), (cx + 430, cy - 315), (cx + 480, cy - 225), (cx - 480, cy - 225)]}
    parts["B2 equator dark glass belt"] = {"poly": [(cx - 510, cy - 90), (cx + 510, cy - 90), (cx + 515, cy + 20), (cx - 515, cy + 20)]}
    parts["B3 lower glass window belt"] = {"poly": [(cx - 485, cy + 125), (cx + 485, cy + 125), (cx + 450, cy + 210), (cx - 450, cy + 210)]}
    parts["C1 diagonal triangulated facade lattice"] = {"poly": [(cx - 430, cy - 140), (cx + 480, cy - 45), (cx + 360, cy + 415), (cx - 500, cy + 210)]}
    parts["C2 bronze panel seam overlay"] = {"poly": [(cx - 470, cy - 430), (cx + 470, cy - 430), (cx + 470, cy + 390), (cx - 470, cy + 390)]}
    parts["S1 display base / shadow footprint"] = {"poly": [(245, 1570), (1455, 1570), (1550, 1730), (160, 1730)]}
    parts["S2 equator internal support ring"] = {"poly": [(cx - 485, cy - 25), (cx + 485, cy - 25), (cx + 485, cy + 45), (cx - 485, cy + 45)]}
    parts["S3 meridian rib alignment strips"] = {"poly": [(cx - 45, cy - 515), (cx + 45, cy - 515), (cx + 45, cy + 515), (cx - 45, cy + 515)]}
    if numbered:
        manual_positions = {
            "A1 red plinth / entrance box": (690, 1510),
            "A2 upper sphere gore shell": (700, 660),
            "A3 lower sphere gore shell": (1040, 1110),
            "B1 upper glass window belt": (1045, 480),
            "B2 equator dark glass belt": (1085, 780),
            "B3 lower glass window belt": (1090, 990),
            "C1 diagonal triangulated facade lattice": (1065, 900),
            "C2 bronze panel seam overlay": (210, 535),
            "S1 display base / shadow footprint": (640, 1695),
            "S2 equator internal support ring": (180, 820),
            "S3 meridian rib alignment strips": (190, 1070),
        }
        for i, (name, payload) in enumerate(parts.items(), start=1):
            poly = payload["poly"]
            cx0 = int(sum(p[0] for p in poly) / len(poly))
            cy0 = int(sum(p[1] for p in poly) / len(poly))
            x, y0 = manual_positions.get(name, (cx0 - 125, cy0 - 16))
            color = RED if name[0] in "AS" else BLUE
            d.line((x + 12, y0 + 16, cx0, cy0), fill=color, width=3)
            label(d, x, y0, f"{i:02d} {name}", color)
    d.text((80, 1815), "Conventions: black = cut/profile, dashed = fold/alignment, blue/red tags = applique/support vs structural parts.", font=FONT_BODY, fill=MUTED)
    return parts


def make_three_view(output_dir: Path) -> Path:
    W, H = 1900, 1320
    img = Image.new("RGBA", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    d.text((60, 45), "Spherical Glass Building - Papercraft Planning Views", font=FONT_H1, fill=INK)
    d.text((60, 98), "Front/side use faceted sphere gores; top footprint defines support rings and red plinth.", font=FONT_BODY, fill=MUTED)
    for title, x in [("Front elevation", 70), ("Side depth", 690), ("Top footprint", 1310)]:
        d.rounded_rectangle((x, 165, x + 520, 1160), radius=18, outline=(205, 214, 226, 255), width=3, fill=PAPER)
        d.text((x + 25, 200), title, font=FONT_H2, fill=INK)
        d.line((x + 25, 244, x + 495, 244), fill=(226, 232, 240, 255), width=3)
    # Front proxy.
    front = Image.new("RGBA", (520, 860), (0, 0, 0, 0))
    draw_sphere_texture(front, 260, 300, 225, 225, full_detail=True)
    draw_red_plinth(ImageDraw.Draw(front), 260, 505, 0.65)
    img.alpha_composite(front, (70, 280))
    # Side proxy is almost identical but narrower.
    side = Image.new("RGBA", (520, 860), (0, 0, 0, 0))
    sd = ImageDraw.Draw(side)
    sd.ellipse((145, 85, 375, 545), fill=BRONZE, outline=CUT, width=5)
    for frac in [-0.55, -0.1, 0.28]:
        y = 315 + int(230 * frac)
        span = int(115 * math.sqrt(max(0, 1 - frac * frac)))
        sd.line((260 - span, y, 260 + span, y), fill=GLASS_DARK if frac > 0.2 else GLASS, width=28)
    for k in [-0.45, 0, 0.45]:
        pts = []
        for i in range(44):
            yn = -0.92 + 1.84 * i / 43
            pts.append((260 + int(k * 115 * math.sqrt(max(0, 1 - yn * yn))), 315 + int(yn * 230)))
        line(sd, pts, fill=BRONZE_DARK, width=3)
    draw_red_plinth(sd, 260, 535, 0.55)
    dashed(sd, (260, 90), (260, 705), width=2)
    side.alpha_composite(side)
    img.alpha_composite(side, (690, 300))
    # Top proxy.
    cx, cy = 1570, 570
    d.ellipse((cx - 210, cy - 210, cx + 210, cy + 210), fill=(232, 213, 199, 255), outline=CUT, width=5)
    d.ellipse((cx - 150, cy - 150, cx + 150, cy + 150), outline=BRONZE_DARK, width=4)
    for i in range(16):
        a = 2 * math.pi * i / 16
        d.line((cx, cy, cx + int(math.cos(a) * 210), cy + int(math.sin(a) * 210)), fill=(130, 102, 91, 120), width=2)
    d.rounded_rectangle((cx - 270, 880, cx + 270, 990), radius=8, fill=RED_BASE, outline=CUT, width=4)
    d.text((1370, 1038), "16-gore sphere + internal equator ring", font=FONT_SMALL, fill=MUTED)
    out = output_dir / "spherical_building_three_view_planning_sketch.png"
    img.convert("RGB").save(out, quality=95)
    return out


def make_sketch_pack(image_path: Path, output_dir: Path) -> dict[str, Any]:
    source = Image.open(image_path).convert("RGB")
    # The stock-photo footer is ignored for design reasoning.
    crop_h = int(source.height * 0.92)
    source_crop = source.crop((0, 0, source.width, crop_h))
    source_thumb = ImageOps.contain(source_crop, (700, 620), Image.Resampling.LANCZOS)
    source_thumb.save(output_dir / "source_image_thumb.png")

    W, H, scale = 1700, 2100, 2
    structural = Image.new("RGBA", (W, H), PAPER)
    d = ImageDraw.Draw(structural)
    d.text((80, 58), "Spherical Glass Building - Structural Sketch", font=FONT_H1, fill=INK)
    d.text((80, 112), "Abstracted as faceted sphere gores + glass belts + diagonal facade lattice + red plinth.", font=FONT_BODY, fill=MUTED)
    parts = draw_spherical_building_shape(structural, numbered=False)
    structural_path = output_dir / "spherical_building_structural_sketch.png"
    structural.resize((W * scale, H * scale), Image.Resampling.LANCZOS).convert("RGB").save(structural_path, quality=95)

    numbered = Image.new("RGBA", (W, H), PAPER)
    d = ImageDraw.Draw(numbered)
    d.text((80, 58), "Spherical Glass Building - Numbered Semantic Parts", font=FONT_H1, fill=INK)
    d.text((80, 112), "Semantic part map before sphere-gore paper layout and RAG-guided support design.", font=FONT_BODY, fill=MUTED)
    draw_spherical_building_shape(numbered, numbered=True)
    numbered_path = output_dir / "spherical_building_numbered_parts_sketch.png"
    numbered.resize((W * scale, H * scale), Image.Resampling.LANCZOS).convert("RGB").save(numbered_path, quality=95)

    three = make_three_view(output_dir)
    contact = Image.new("RGB", (2400, 1500), (246, 248, 251))
    cd = ImageDraw.Draw(contact)
    cd.text((60, 45), "Spherical glass building abstraction sheet", font=FONT_H1, fill=INK)
    for (name, path), pos in zip(
        [
            ("source crop", output_dir / "source_image_thumb.png"),
            ("structural sketch", structural_path),
            ("numbered parts", numbered_path),
            ("three-view plan", three),
        ],
        [(70, 150), (640, 150), (1210, 150), (1780, 150)],
    ):
        im = Image.open(path).convert("RGB")
        thumb = ImageOps.contain(im, (520, 1080), Image.Resampling.LANCZOS)
        contact.paste(thumb, pos)
        cd.text((pos[0], pos[1] + thumb.height + 25), name, font=FONT_BODY, fill=INK)
    contact_path = output_dir / "spherical_building_sketch_contact_sheet.png"
    contact.save(contact_path, quality=95)
    manifest = {
        "input_image": str(image_path),
        "part_count": len(parts),
        "parts": [{"id": i + 1, "name": name, "poly": payload["poly"]} for i, (name, payload) in enumerate(parts.items())],
        "outputs": [str(structural_path), str(numbered_path), str(three), str(contact_path)],
        "design_note": "Spherical glass building uses 16-gore sphere shells, latitude belt appliques, diagonal lattice overlay, red plinth and internal rings.",
    }
    (output_dir / "sketch_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def build_query_packet(manifest: dict[str, Any], output_dir: Path) -> Path:
    query = {
        "object_type": "spherical_glass_building",
        "image_part_segmentation": {
            "source": "structural_sketch",
            "parts": manifest["parts"],
            "semantic_groups": {
                "structure": ["red plinth / entrance box", "upper sphere gore shell", "lower sphere gore shell"],
                "applique": ["upper glass window belt", "equator dark glass belt", "lower glass window belt", "diagonal triangulated facade lattice", "bronze panel seam overlay"],
                "support": ["display base / shadow footprint", "equator internal support ring", "meridian rib alignment strips"],
            },
        },
        "mesh_analysis": {
            "source": "sketch_structural_proxy_before_mesh",
            "quality": "clean_abstracted_spherical_massing",
            "mass_graph": [
                {"id": "sphere_shell", "type": "round_or_curved dome_petals segmented_dome", "gore_count": 16},
                {"id": "latitude_belts", "type": "facade_texture_panel repeated_window_appliques window_applique_grid", "band_count": 3},
                {"id": "diagonal_lattice", "type": "facade_applique_sheet_pattern buttress_strip", "strip_count": 12},
                {"id": "red_plinth", "type": "rectangular_box_shell display_base", "height_ratio": 0.18},
                {"id": "internal_support", "type": "internal_roof_rib alignment_slot", "ring_count": 3},
            ],
            "failure_modes": [
                "raw_mesh_triangle_unfolding_would_be_too_fragmented",
                "full_photo_texture_includes_watermark_and_perspective_distortion",
                "sphere_needs_gore_panels_and_internal_rings_for_buildability",
            ],
        },
        "style_features": {
            "archetype": "modern_round_glass_building",
            "roof_type": ["sphere", "round_or_curved", "segmented_dome"],
            "facade_detail_density": "medium_high",
            "needs_internal_support": True,
            "preferred_templates": [
                "dome_petals",
                "segmented_dome",
                "octagonal_drum",
                "internal_roof_rib",
                "facade_texture_panel",
                "window_applique_grid",
                "repeated_window_appliques",
                "buttress_strip",
                "rectangular_box_shell",
                "display_base",
                "alignment_slot",
            ],
        },
    }
    out = output_dir / "rag_query_from_spherical_building_sketch.json"
    out.write_text(json.dumps(query, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def rerank_spherical_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for case in cases:
        title = str(case.get("title", "")).lower()
        classification = str(case.get("classification", ""))
        tags = set(case.get("structure_tags", []) or [])
        templates = set(case.get("template_candidates", []) or [])
        score = float(case.get("score", 0.0))
        bonus = 0.0
        if "round_or_curved" in tags:
            bonus += 0.7
        if "dome" in tags:
            bonus += 0.55
        if {"dome_petals", "segmented_dome"} & templates:
            bonus += 0.62
        if "octagonal_drum" in templates:
            bonus += 0.22
        if {"internal_roof_rib", "alignment_slot"} & templates:
            bonus += 0.34
        if {"facade_texture_panel", "window_applique_grid", "repeated_window_appliques"} & templates:
            bonus += 0.42
        if {"rectangular_box_shell", "display_base"} & templates:
            bonus += 0.18
        if "temple of heaven" in title or "sultan ahmet" in title or "taj mahal" in title:
            bonus += 0.35
        if "basilica" in title or "florence cathedral" in title:
            bonus += 0.28
        if "colosseum" in title or "arc de triomphe" in title or "leaning tower" in title:
            bonus += 0.12
        if "scene_diorama" in classification:
            bonus -= 0.15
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
    result["retrieved_cases"] = rerank_spherical_cases(result.get("retrieved_cases", []))
    result["rerank_note"] = "Spherical glass building rerank: prioritize round/dome gore panels, internal ribs, facade/window appliques and display-base rules."
    reranked = output_dir / "rag_result_reranked.json"
    reranked.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def design_spec(rag: dict[str, Any]) -> dict[str, Any]:
    refs = rag.get("retrieved_cases", [])[:6]
    return {
        "version": "spherical_glass_building_rag_v1",
        "principle": "Build the sphere as 16 curved gore panels split into upper/lower hemispheres; glass bands and diagonal facade lines are separate appliques.",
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
            {"code": "A1", "name": "red plinth / entrance box", "layer": "L1_main_structure"},
            {"code": "A2", "name": "upper sphere gore shell x16", "layer": "L1_main_structure"},
            {"code": "A3", "name": "lower sphere gore shell x16", "layer": "L1_main_structure"},
            {"code": "B1", "name": "upper glass window belt applique", "layer": "L4_visual_appliques"},
            {"code": "B2", "name": "equator dark glass belt applique", "layer": "L4_visual_appliques"},
            {"code": "B3", "name": "lower glass window belt applique", "layer": "L4_visual_appliques"},
            {"code": "C1", "name": "diagonal triangulated facade lattice", "layer": "L4_visual_appliques"},
            {"code": "C2", "name": "bronze panel seam overlay strips", "layer": "L4_visual_appliques"},
            {"code": "S1", "name": "display base / shadow footprint", "layer": "L2_connection_system"},
            {"code": "S2", "name": "equator internal support ring", "layer": "L2_connection_system"},
            {"code": "S3", "name": "meridian rib alignment strips", "layer": "L2_connection_system"},
        ],
        "assembly_order": [
            "Score all dashed fold lines before cutting.",
            "Build A1 red plinth box and glue it to S1 display base.",
            "Pre-curve A2 upper gore panels; glue them edge-to-edge into a shallow upper hemisphere.",
            "Pre-curve A3 lower gore panels; leave the bottom opening slightly wider for the plinth collar.",
            "Insert S2 equator ring between A2 and A3, then close the sphere around the ring.",
            "Add S3 meridian ribs inside before the final gore seam is sealed.",
            "Wrap B1, B2 and B3 glass belts around the sphere, aligning them to latitude guide marks.",
            "Attach C1 diagonal lattice and C2 bronze seam overlays only after the sphere is round and stable.",
        ],
        "official_style_rules_applied": [
            "Round/dome references guide the sphere as large gores, not dense raw mesh triangles.",
            "Facade details are separated into applique belts so the shell stays buildable.",
            "Internal rings are mandatory because a paper sphere collapses without support.",
            "Glass/bronze texture is redrawn as clean vector-like bands instead of using the watermarked photo.",
            "The red base is a real structural plinth, not just a printed texture.",
        ],
    }


def gore_outline(cx: int, y: int, h: int, half_w: int, upper: bool = True) -> list[tuple[int, int]]:
    pts_left = []
    pts_right = []
    steps = 28
    for i in range(steps + 1):
        t = i / steps
        width = int(half_w * math.sin(math.pi * t / 2)) if upper else int(half_w * math.cos(math.pi * t / 2))
        yy = y + int(t * h)
        pts_left.append((cx - width, yy))
        pts_right.append((cx + width, yy))
    return pts_left + list(reversed(pts_right))


def draw_gore_panel(
    draw: ImageDraw.ImageDraw,
    cx: int,
    y: int,
    h: int,
    half_w: int,
    code: str,
    idx: int,
    glue: GlueNumbers,
    *,
    upper: bool,
) -> None:
    pts = gore_outline(cx, y, h, half_w, upper=upper)
    polygon(draw, pts, fill=BRONZE if idx % 2 else BRONZE_LIGHT, outline=CUT, width=3)
    line(draw, [(cx, y), (cx, y + h)], fill=BRONZE_DARK, width=2)
    for frac, color in [(0.30, GLASS_LIGHT), (0.55, GLASS if upper else GLASS_DARK), (0.78, GLASS_DARK if not upper else BRONZE_DARK)]:
        yy = y + int(h * frac)
        draw.line((cx - half_w + 12, yy, cx + half_w - 12, yy), fill=color, width=18)
    dashed(draw, pts[0], pts[-1], width=2)
    marker(draw, cx, y + h + 22, glue.next(), BLUE)
    draw.text((cx - 26, y + h // 2 - 10), f"{code}-{idx:02d}", font=FONT_TINY, fill=INK)


def draw_gore_sheet(draw: ImageDraw.ImageDraw, x: int, y: int, code: str, name: str, glue: GlueNumbers, *, upper: bool) -> None:
    part_label(draw, x, y - 55, code, name, BLUE)
    for i in range(16):
        cx = x + 65 + (i % 8) * 210
        yy = y + (i // 8) * 650
        draw_gore_panel(draw, cx, yy, 480, 60, code, i + 1, glue, upper=upper)


def draw_belt_applique(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int], code: str, name: str, glue: GlueNumbers, *, dark: bool = False) -> None:
    fill = GLASS_DARK if dark else GLASS_LIGHT
    rect(draw, r, fill, CUT, 4)
    x0, y0, x1, y1 = r
    cols = 18
    for i in range(1, cols):
        x = x0 + (x1 - x0) * i // cols
        draw.line((x, y0, x, y1), fill=(35, 44, 50, 180), width=2)
        if i % 4 == 0:
            dashed(draw, (x, y0), (x, y1), width=2)
    for y in [y0 + (y1 - y0) // 3, y0 + 2 * (y1 - y0) // 3]:
        draw.line((x0, y, x1, y), fill=(35, 44, 50, 160), width=2)
    add_tab(draw, "left", r, glue, length=42)
    add_tab(draw, "right", r, glue, length=42)
    part_label(draw, x0 + 12, y0 + 12, code, name, BLUE)


def draw_lattice_strip(draw: ImageDraw.ImageDraw, r: tuple[int, int, int, int], code: str, name: str, glue: GlueNumbers) -> None:
    rect(draw, r, (244, 229, 218, 255), CUT, 4)
    x0, y0, x1, y1 = r
    for x in range(x0 - 60, x1, 135):
        draw.line((x, y1, x + 115, y0), fill=BRONZE_DARK, width=5)
        draw.line((x + 65, y0, x + 180, y1), fill=BRONZE_DARK, width=4)
    for x in range(x0 + 120, x1, 240):
        dashed(draw, (x, y0), (x, y1), width=2)
    add_tab(draw, "left", r, glue, length=36)
    add_tab(draw, "right", r, glue, length=36)
    part_label(draw, x0 + 12, y0 + 12, code, name, BLUE)


def draw_box_net(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, dpt: int, code: str, name: str, glue: GlueNumbers, fill=RED_BASE) -> None:
    front = (x + dpt, y + dpt, x + dpt + w, y + dpt + h)
    left = (x, y + dpt, x + dpt, y + dpt + h)
    right = (x + dpt + w, y + dpt, x + dpt + w + dpt, y + dpt + h)
    back = (x + dpt + w + dpt, y + dpt, x + dpt + w + dpt + w, y + dpt + h)
    top = (x + dpt, y, x + dpt + w, y + dpt)
    bottom = (x + dpt, y + dpt + h, x + dpt + w, y + dpt + h + dpt)
    for rr in [left, front, right, back, top, bottom]:
        rect(draw, rr, fill, CUT, 4)
    for p0, p1 in [
        ((front[0], front[1]), (front[0], front[3])),
        ((front[2], front[1]), (front[2], front[3])),
        ((front[0], front[1]), (front[2], front[1])),
        ((front[0], front[3]), (front[2], front[3])),
    ]:
        dashed(draw, p0, p1, width=3)
    for edge, rr in [("left", left), ("right", back), ("top", top), ("bottom", bottom)]:
        add_tab(draw, edge, rr, glue, length=42)
    # Entrance detail on front face.
    for xw in range(front[0] + 65, front[2] - 60, 95):
        draw.line((xw, front[1] + 30, xw + 35, front[3] - 30), fill=RED_BASE_DARK, width=4)
    rect(draw, (front[0] + 260, front[1] + 80, front[0] + 380, front[3] - 30), (82, 60, 52, 255), CUT, 3)
    part_label(draw, front[0] + 12, front[1] + 12, code, name, RED)


def draw_support_rings(draw: ImageDraw.ImageDraw, cx: int, cy: int) -> None:
    for idx, (r, color, text) in enumerate([(330, RED, "S2 equator ring"), (245, BLUE, "S2 inner ring"), (145, GREEN, "bottom collar opening")], start=1):
        pts = [(int(cx + math.cos(2 * math.pi * i / 16) * r), int(cy + math.sin(2 * math.pi * i / 16) * r)) for i in range(16)]
        line(draw, pts + [pts[0]], fill=color, width=4)
        dtx = cx + r + 36
        draw.text((dtx, cy - r // 2 + idx * 35), text, font=FONT_BODY, fill=color)
    part_label(draw, cx - 300, cy - 390, "S2", "internal support rings", RED)


def make_proxy_preview(output_dir: Path) -> Path:
    img = Image.new("RGBA", (1600, 1250), (246, 248, 251, 255))
    d = ImageDraw.Draw(img)
    d.text((55, 35), "Assembled proxy - spherical glass building", font=FONT_H1, fill=INK)
    draw_sphere_texture(img, 800, 520, 410, 410, full_detail=True)
    draw_red_plinth(d, 800, 910, 0.95)
    d.text((60, 1190), "Proxy: 16-gore sphere + latitude glass belts + diagonal lattice applique + red plinth + support rings.", font=FONT_BODY, fill=MUTED)
    out = output_dir / "spherical_building_assembled_proxy_preview.png"
    img.convert("RGB").save(out, quality=95)
    return out


def make_print_pages(spec: dict[str, Any], output_dir: Path) -> list[Path]:
    glue = GlueNumbers()
    pages: list[Image.Image] = []

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 1 - Upper Sphere Gore Shell", 1, "Cut 16 upper gores; pre-curve before gluing edge-to-edge.")
    draw_gore_sheet(d, 190, 430, "A2", "upper sphere gore shell x16", glue, upper=True)
    d.text((190, 1900), "Assembly note: join A2-01 to A2-16 around the top pole; do not flatten after scoring.", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 2 - Lower Sphere Gore Shell", 2, "Lower gores include darker glass and underside compression zone.")
    draw_gore_sheet(d, 190, 430, "A3", "lower sphere gore shell x16", glue, upper=False)
    d.text((190, 1900), "Leave the lower opening loose until A1 plinth and S2/S3 supports are aligned.", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 3 - Glass Belts and Facade Appliques", 3, "These parts wrap onto the sphere after the shell is round.")
    draw_belt_applique(d, (180, 360, 2100, 520), "B1", "upper glass window belt applique", glue)
    draw_belt_applique(d, (180, 720, 2100, 900), "B2", "equator dark glass belt applique", glue, dark=True)
    draw_belt_applique(d, (180, 1110, 2100, 1270), "B3", "lower glass window belt applique", glue)
    draw_lattice_strip(d, (180, 1510, 2100, 1695), "C1", "diagonal triangulated facade lattice", glue)
    draw_lattice_strip(d, (180, 1890, 1840, 2025), "C2", "bronze panel seam overlay strips", glue)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 4 - Red Plinth and Display Base", 4, "The plinth is structural and carries the sphere.")
    draw_box_net(d, 170, 430, 780, 430, 170, "A1", "red plinth / entrance box", glue)
    base = (230, 1560, 2050, 2580)
    rect(d, base, (239, 236, 220, 255), CUT, 5)
    part_label(d, 260, 1600, "S1", "display base / shadow footprint", RED)
    d.ellipse((720, 1750, 1560, 2490), outline=SHADOW, width=8)
    d.ellipse((905, 1915, 1375, 2330), outline=GREEN, width=5)
    d.text((955, 2365), "green ring = plinth collar opening", font=FONT_BODY, fill=GREEN)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Print Sheet 5 - Internal Rings and Rib Alignment", 5, "Support pieces prevent the paper sphere from collapsing.")
    draw_support_rings(d, 720, 930)
    for i, y in enumerate([1700, 1870, 2040, 2210], start=1):
        rect(d, (260, y, 1580, y + 82), (246, 248, 250, 255), BRONZE_DARK, 3)
        dashed(d, (360, y + 41), (1480, y + 41), width=2)
        part_label(d, 275, y + 16, f"S3-{i}", "meridian rib alignment strip", RED)
    d.text((260, 2450), "Fold legend: solid black = cut, dashed gray = score/fold, red/blue dots = matching glue markers.", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    paths = []
    for idx, page in enumerate(pages, start=1):
        path = output_dir / f"print_sheet_{idx:02d}.png"
        page.convert("RGB").save(path, quality=95)
        paths.append(path)
    make_pdf(paths, output_dir / "printable_net_spherical_building_rag.pdf")
    return paths


def make_instruction_pages(spec: dict[str, Any], output_dir: Path) -> list[Path]:
    structural = Image.open(output_dir / "spherical_building_structural_sketch.png").convert("RGB")
    numbered = Image.open(output_dir / "spherical_building_numbered_parts_sketch.png").convert("RGB")
    three = Image.open(output_dir / "spherical_building_three_view_planning_sketch.png").convert("RGB")
    proxy = Image.open(output_dir / "spherical_building_assembled_proxy_preview.png").convert("RGB")
    pages = []

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 1 - Design Basis", 6, "Latest scheme: structural sketch + round-form RAG + layered sphere paper engineering.")
    paste_fit(p, structural, (130, 250, 1040, 1780))
    paste_fit(p, proxy, (1180, 280, 2290, 1320))
    d.text((1180, 1400), "Layer logic", font=FONT_H2, fill=INK)
    for i, text in enumerate(spec["official_style_rules_applied"]):
        d.text((1180, 1460 + i * 48), f"- {text}", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 2 - RAG References Used", 7, "RAG favors official dome/gores, round supports, and facade applique patterns.")
    y = 250
    for i, ref in enumerate(spec["rag_references"][:6], start=1):
        box = (150, y, 2320, y + 290)
        d.rounded_rectangle(box, radius=18, outline=(215, 223, 235, 255), width=3, fill=(250, 252, 255, 255))
        marker(d, box[0] + 35, box[1] + 42, str(i))
        d.text((box[0] + 80, box[1] + 25), f"{ref['contents_id']} - {ref['title']}", font=FONT_H2, fill=INK)
        d.text((box[0] + 80, box[1] + 75), f"{ref['classification']} / reranked score: {ref['score']}", font=FONT_BODY, fill=MUTED)
        d.text((box[0] + 80, box[1] + 118), "Reuse: " + ", ".join(ref.get("reuse", [])[:8]), font=FONT_BODY, fill=INK)
        patterns = ", ".join(ref.get("learned_patterns", [])[:4]) or "round/dome case-level support pattern"
        d.text((box[0] + 80, box[1] + 160), "Patterns: " + patterns, font=FONT_BODY, fill=MUTED)
        y += 330
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 3 - Assembly Sequence", 8, "Build both hemispheres around the support ring, then add applique bands.")
    y = 270
    for i, step in enumerate(spec["assembly_order"], start=1):
        marker(d, 170, y + 22, str(i))
        d.text((220, y), step, font=FONT_BODY, fill=INK)
        y += 95
    paste_fit(p, numbered, (170, 1080, 1160, 2550))
    paste_fit(p, three, (1260, 1110, 2290, 1850))
    d.text((1260, 1940), "Critical checks before final glue", font=FONT_H2, fill=INK)
    for i, text in enumerate(["A2/A3 gores close without twisting.", "S2 ring sits on the equator, not below the dark glass band.", "B1/B2/B3 align to latitude marks before C1 lattice is attached.", "The red plinth is centered under the lower opening."]):
        d.text((1260, 2000 + i * 45), f"- {text}", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    p = Image.new("RGBA", PAGE, PAPER)
    d = ImageDraw.Draw(p)
    draw_header(d, "Instructions 4 - Part Inventory", 9, "Parts are grouped by structure, support and applique layers.")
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
    d.text((150, 2910), "This is a software-side official-style sphere papercraft. Physical print-cut-glue validation is still required.", font=FONT_BODY, fill=MUTED)
    pages.append(p)

    paths = []
    for idx, page in enumerate(pages, start=1):
        path = output_dir / f"instruction_page_{idx:02d}.png"
        page.convert("RGB").save(path, quality=95)
        paths.append(path)
    make_pdf(paths, output_dir / "assembly_instructions_spherical_building_rag.pdf")
    return paths


def make_contact_sheet(output_dir: Path) -> Path:
    sheet = Image.new("RGB", (2400, 1600), (246, 248, 251))
    d = ImageDraw.Draw(sheet)
    d.text((60, 40), "Spherical glass building sketch-RAG papercraft pack", font=FONT_H1, fill=INK)
    items = [
        ("source crop", output_dir / "source_image_thumb.png"),
        ("structural sketch", output_dir / "spherical_building_structural_sketch.png"),
        ("assembled proxy", output_dir / "spherical_building_assembled_proxy_preview.png"),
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
    out = output_dir / "spherical_building_rag_overview_contact_sheet.png"
    sheet.save(out, quality=95)
    return out


def export_glb(output_dir: Path) -> Path | None:
    try:
        import trimesh
    except Exception:
        return None
    scene = trimesh.Scene()
    sphere = trimesh.creation.uv_sphere(radius=1.55, count=[32, 16])
    sphere.visual.vertex_colors = (192, 151, 128, 255)
    sphere.apply_translation((0, 0, 1.75))
    scene.add_geometry(sphere, node_name="16_gore_spherical_shell_proxy")
    for z, color, name in [(1.28, (198, 223, 229, 255), "upper_glass_belt"), (1.75, (50, 62, 68, 255), "equator_dark_glass_belt"), (2.15, (145, 178, 188, 255), "lower_glass_belt")]:
        band = trimesh.creation.cylinder(radius=1.58, height=0.04, sections=32)
        band.apply_scale((1, 1, 1))
        band.apply_translation((0, 0, z))
        band.visual.vertex_colors = color
        scene.add_geometry(band, node_name=name)
    plinth = trimesh.creation.box(extents=(1.7, 1.05, 0.45))
    plinth.apply_translation((0, 0, 0.35))
    plinth.visual.vertex_colors = (180, 47, 34, 255)
    scene.add_geometry(plinth, node_name="red_plinth")
    base = trimesh.creation.box(extents=(3.8, 2.3, 0.08))
    base.apply_translation((0, 0, 0.04))
    base.visual.vertex_colors = (239, 236, 220, 255)
    scene.add_geometry(base, node_name="display_base")
    out = output_dir / "spherical_building_proxy.glb"
    scene.export(out)
    return out


def write_report(output_dir: Path, spec: dict[str, Any], glb: Path | None) -> None:
    lines = [
        "# Spherical glass building sketch-RAG papercraft report",
        "",
        "## Method",
        "",
        "- Input image is converted into a semantic spherical-building sketch.",
        "- RAG is reranked toward round/dome/gores, facade applique and internal support official cases.",
        "- Paper design uses upper/lower 16-gore hemispheres, glass belt appliques, diagonal lattice overlays and a red structural plinth.",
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
        "- printable_net_spherical_building_rag.pdf",
        "- assembly_instructions_spherical_building_rag.pdf",
        "- spherical_building_proxy.glb" if glb else "- GLB export unavailable",
        "- rendered_pdf_qa_contact_sheet.png",
        "",
        "## Risk",
        "",
        "- A true sphere is approximated by 16 gores, so the final model is faceted.",
        "- Direct photo texture is avoided because the source includes watermark/perspective distortion.",
        "- Physical build validation is required to tune gore width and support-ring stiffness.",
    ]
    (output_dir / "spherical_building_rag_report.md").write_text("\n".join(lines), encoding="utf-8")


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
    (args.output_dir / "design_spec_spherical_building_rag.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    make_proxy_preview(args.output_dir)
    print_pages = make_print_pages(spec, args.output_dir)
    instruction_pages = make_instruction_pages(spec, args.output_dir)
    overview = make_contact_sheet(args.output_dir)
    rendered = []
    rendered += render_pdf(args.output_dir / "printable_net_spherical_building_rag.pdf", args.output_dir / "rendered_pdf_checks", max_pages=5)
    rendered += render_pdf(args.output_dir / "assembly_instructions_spherical_building_rag.pdf", args.output_dir / "rendered_pdf_checks", max_pages=4)
    qa = make_pdf_qa_contact(rendered, args.output_dir) if rendered else None
    glb = export_glb(args.output_dir)
    write_report(args.output_dir, spec, glb)
    summary = {
        "status": "spherical_glass_building_sketch_rag_papercraft_generated_needs_physical_validation",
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
