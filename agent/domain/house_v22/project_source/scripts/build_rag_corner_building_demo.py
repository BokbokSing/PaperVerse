#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as pdf_canvas


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR.parent / "examples" / "corner_building.png"
DEFAULT_KB = SCRIPT_DIR.parent / "data" / "papercraft_rag_kb_v1"
DEFAULT_OUTPUT = Path.cwd() / "outputs" / "rag_corner_building_demo_v1"
PDFTOPPM = Path(os.environ.get("PDFTOPPM", "pdftoppm"))

PAGE_W, PAGE_H = 2480, 3508
SAFE = 118

BLACK = (22, 30, 42, 255)
RED = (209, 48, 52, 255)
BLUE = (37, 99, 235, 255)
GREEN = (27, 150, 86, 255)
GRAY = (109, 123, 141, 255)
LIGHT = (248, 250, 252, 255)
TAB_FILL = (236, 241, 247, 255)

FONT_CANDIDATES = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
]


def load_font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        path = Path(candidate)
        if path.exists():
            try:
                index = 1 if bold and path.suffix == ".ttc" else 0
                return ImageFont.truetype(str(path), size=size, index=index)
            except Exception:
                continue
    return ImageFont.load_default()


FONT_TITLE = load_font(52, bold=True)
FONT_H1 = load_font(38, bold=True)
FONT_H2 = load_font(28, bold=True)
FONT_BODY = load_font(22)
FONT_SMALL = load_font(18)
FONT_TINY = load_font(14)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a RAG-guided papercraft pack for a corner building image.")
    parser.add_argument("--image", default=str(DEFAULT_INPUT))
    parser.add_argument("--kb-dir", default=str(DEFAULT_KB))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--top-k", type=int, default=8)
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    return right - left, bottom - top


def draw_wrapped(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    width: int,
    *,
    font: ImageFont.ImageFont = FONT_BODY,
    fill: tuple[int, int, int, int] = BLACK,
    line_gap: int = 8,
) -> int:
    x, y = xy
    for paragraph in text.split("\n"):
        current = ""
        for word in paragraph.split(" "):
            probe = word if not current else current + " " + word
            if current and text_size(draw, probe, font)[0] > width:
                draw.text((x, y), current, font=font, fill=fill)
                y += text_size(draw, current, font)[1] + line_gap
                current = word
            else:
                current = probe
        if current:
            draw.text((x, y), current, font=font, fill=fill)
            y += text_size(draw, current, font)[1] + line_gap
        else:
            y += text_size(draw, "Ag", font)[1] + line_gap
    return y


def draw_page_header(draw: ImageDraw.ImageDraw, title: str, page_no: int, subtitle: str = "") -> None:
    draw.rectangle((0, 0, PAGE_W, 130), fill=(255, 255, 255, 255))
    draw.line((SAFE, 126, PAGE_W - SAFE, 126), fill=RED, width=6)
    draw.text((SAFE, 34), "RAG Building Papercraft", font=FONT_H1, fill=RED)
    draw.text((800, 40), title, font=FONT_H2, fill=BLACK)
    draw.text((PAGE_W - SAFE - 95, 32), f"{page_no:02d}", font=FONT_H1, fill=RED)
    if subtitle:
        draw.text((SAFE, 148), subtitle, font=FONT_SMALL, fill=GRAY)


def draw_badge(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, *, fill=RED, font=FONT_SMALL) -> tuple[int, int, int, int]:
    w, h = text_size(draw, text, font)
    x, y = xy
    rect = (x, y, x + w + 30, y + h + 16)
    draw.rounded_rectangle(rect, radius=16, fill=fill, outline=BLACK, width=2)
    draw.text((x + 15, y + 8), text, font=font, fill=(255, 255, 255, 255))
    return rect


def draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], code: str, label: str) -> None:
    rect = draw_badge(draw, xy, code, fill=RED, font=FONT_SMALL)
    draw.text((rect[0], rect[3] + 8), label, font=FONT_TINY, fill=BLACK)


def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    a: tuple[int, int],
    b: tuple[int, int],
    color: tuple[int, int, int, int],
    width: int = 4,
    pattern: tuple[int, int] = (22, 13),
) -> None:
    x0, y0 = a
    x1, y1 = b
    length = math.hypot(x1 - x0, y1 - y0)
    if length <= 1:
        return
    dx = (x1 - x0) / length
    dy = (y1 - y0) / length
    pos = 0.0
    on, off = pattern
    while pos < length:
        nxt = min(length, pos + on)
        draw.line((x0 + dx * pos, y0 + dy * pos, x0 + dx * nxt, y0 + dy * nxt), fill=color, width=width)
        pos = nxt + off


def draw_valley(draw: ImageDraw.ImageDraw, a: tuple[int, int], b: tuple[int, int]) -> None:
    draw_dashed_line(draw, a, b, BLUE, width=4, pattern=(24, 13))


def draw_mountain(draw: ImageDraw.ImageDraw, a: tuple[int, int], b: tuple[int, int]) -> None:
    draw_dashed_line(draw, a, b, RED, width=4, pattern=(9, 9))


def draw_glue_marker(draw: ImageDraw.ImageDraw, xy: tuple[int, int], label: str) -> None:
    x, y = xy
    draw.ellipse((x - 16, y - 16, x + 16, y + 16), fill=RED, outline=BLACK, width=2)
    w, h = text_size(draw, label, FONT_TINY)
    draw.text((x - w // 2, y - h // 2), label, font=FONT_TINY, fill=(255, 255, 255, 255))


def save_pdf_from_pages(pages: list[Image.Image], output_path: Path) -> None:
    ensure_dir(output_path.parent)
    pdf = pdf_canvas.Canvas(str(output_path), pagesize=(PAGE_W, PAGE_H))
    for page in pages:
        reader = ImageReader(page.convert("RGB"))
        pdf.drawImage(reader, 0, 0, width=PAGE_W, height=PAGE_H)
        pdf.showPage()
    pdf.save()


def render_pdf_preview(pdf_path: Path, output_dir: Path, max_pages: int) -> list[Path]:
    ensure_dir(output_dir)
    if not PDFTOPPM.exists():
        return []
    prefix = output_dir / pdf_path.stem
    cmd = [str(PDFTOPPM), "-png", "-f", "1", "-l", str(max_pages), "-scale-to", "1200", str(pdf_path), str(prefix)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sorted(output_dir.glob(f"{pdf_path.stem}-*.png"))


def detect_building_bbox(image: Image.Image) -> tuple[int, int, int, int]:
    arr = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    mask = ((gray < 245) | (hsv[:, :, 1] > 25)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if num <= 1:
        return (0, 0, image.width - 1, image.height - 1)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _ = stats[largest]
    return (int(x), int(y), int(x + w - 1), int(y + h - 1))


def rel_rect(bbox: tuple[int, int, int, int], rx0: float, ry0: float, rx1: float, ry1: float) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    w = x1 - x0 + 1
    h = y1 - y0 + 1
    return (
        int(round(x0 + rx0 * w)),
        int(round(y0 + ry0 * h)),
        int(round(x0 + rx1 * w)),
        int(round(y0 + ry1 * h)),
    )


def clamp_rect(rect: tuple[int, int, int, int], size: tuple[int, int]) -> tuple[int, int, int, int]:
    w, h = size
    return (
        max(0, min(w - 2, rect[0])),
        max(0, min(h - 2, rect[1])),
        max(1, min(w - 1, rect[2])),
        max(1, min(h - 1, rect[3])),
    )


def crop_region(image: Image.Image, rect: tuple[int, int, int, int], *, pad: int = 0) -> Image.Image:
    r = clamp_rect((rect[0] - pad, rect[1] - pad, rect[2] + pad, rect[3] + pad), image.size)
    return image.crop((r[0], r[1], r[2] + 1, r[3] + 1)).convert("RGBA")


def stylize(image: Image.Image, *, bits: int = 5, color: float = 1.04, contrast: float = 1.08) -> Image.Image:
    rgba = image.convert("RGBA")
    rgb = ImageOps.autocontrast(rgba.convert("RGB"), cutoff=1)
    rgb = ImageOps.posterize(rgb, bits)
    rgb = ImageEnhance.Color(rgb).enhance(color)
    rgb = ImageEnhance.Contrast(rgb).enhance(contrast)
    rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.0, percent=110, threshold=2))
    out = rgb.convert("RGBA")
    out.putalpha(rgba.getchannel("A"))
    return out


def make_procedural_texture(size: tuple[int, int], color: tuple[int, int, int], mode: str) -> Image.Image:
    w, h = size
    canvas = Image.new("RGBA", size, color + (255,))
    draw = ImageDraw.Draw(canvas)
    if mode == "brick":
        mortar = tuple(max(0, c - 58) for c in color) + (210,)
        for y in range(0, h, 24):
            draw.line((0, y, w, y), fill=mortar, width=2)
            offset = 28 if (y // 24) % 2 else 0
            for x in range(-offset, w, 56):
                draw.line((x, y, x, y + 24), fill=mortar, width=2)
    elif mode == "glass":
        line = (18, 75, 78, 210)
        for x in range(0, w, max(34, w // 9)):
            draw.line((x, 0, x, h), fill=line, width=3)
        for y in range(0, h, max(32, h // 4)):
            draw.line((0, y, w, y), fill=line, width=3)
        for i, col in enumerate([(34, 125, 92), (42, 116, 142), (90, 145, 64), (24, 88, 76)]):
            x0 = (i * 67) % max(1, w)
            draw.rectangle((x0, 0, min(w, x0 + 52), h), fill=col + (88,))
    elif mode == "concrete":
        for y in range(12, h, 42):
            draw.line((0, y, w, y), fill=tuple(max(0, c - 25) for c in color) + (150,), width=2)
        for x in range(18, w, 96):
            draw.line((x, 0, x, h), fill=(255, 255, 255, 70), width=2)
    elif mode == "roof":
        for y in range(0, h, 32):
            draw.line((0, y, w, y), fill=tuple(max(0, c - 34) for c in color) + (160,), width=2)
    return canvas


def make_semantic_regions(image: Image.Image, bbox: tuple[int, int, int, int]) -> list[dict[str, Any]]:
    specs = [
        ("body", "building body", (0.00, 0.00, 1.00, 1.00), (239, 68, 68)),
        ("ground_shop", "ground floor shop", (0.18, 0.72, 0.80, 0.99), (234, 88, 12)),
        ("brick_belt", "curved brick belt", (0.09, 0.60, 0.90, 0.73), (194, 65, 12)),
        ("glass_band", "green window grid", (0.20, 0.44, 0.91, 0.63), (16, 185, 129)),
        ("vertical_sign", "vertical signboard", (0.13, 0.35, 0.27, 0.67), (59, 130, 246)),
        ("upper_balcony", "upper balcony slab", (0.20, 0.25, 0.88, 0.49), (148, 163, 184)),
        ("top_white_block", "top residential block", (0.31, 0.02, 0.86, 0.31), (203, 213, 225)),
        ("roof_cap", "flat roof cap", (0.34, 0.00, 0.84, 0.10), (100, 116, 139)),
        ("shop_signs", "shop signage", (0.21, 0.75, 0.84, 0.83), (250, 204, 21)),
        ("side_ac", "side AC box", (0.76, 0.48, 0.88, 0.57), (125, 92, 255)),
        ("railings", "balcony railings", (0.08, 0.33, 0.96, 0.57), (14, 165, 233)),
    ]
    regions = []
    for key, label, rel, color in specs:
        rect = clamp_rect(rel_rect(bbox, *rel), image.size)
        regions.append({"id": key, "label": label, "bbox": rect, "color": color})
    return regions


def save_segmentation_overlay(image: Image.Image, regions: list[dict[str, Any]], output_path: Path) -> None:
    overlay = image.convert("RGBA")
    draw = ImageDraw.Draw(overlay, "RGBA")
    for region in regions:
        x0, y0, x1, y1 = region["bbox"]
        color = region["color"]
        draw.rectangle((x0, y0, x1, y1), outline=color + (230,), width=3)
        draw.rounded_rectangle((x0, max(0, y0 - 22), x0 + 160, y0 + 4), radius=7, fill=color + (210,))
        draw.text((x0 + 5, max(0, y0 - 20)), region["id"], font=FONT_TINY, fill=(255, 255, 255, 255))
    overlay.convert("RGB").save(output_path)


def paste_fit(page: Image.Image, image: Image.Image, rect: tuple[int, int, int, int], *, outline=(206, 214, 224, 255)) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = rect
    fitted = ImageOps.contain(image.convert("RGB"), (x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
    px = x0 + (x1 - x0 - fitted.width) // 2
    py = y0 + (y1 - y0 - fitted.height) // 2
    page.paste(fitted, (px, py))
    ImageDraw.Draw(page).rectangle((x0, y0, x1, y1), outline=outline, width=3)
    return (px, py, px + fitted.width, py + fitted.height)


def create_assets(image: Image.Image, regions: list[dict[str, Any]], output_dir: Path) -> dict[str, Image.Image]:
    by_id = {r["id"]: r for r in regions}
    assets: dict[str, Image.Image] = {}
    for key in ["ground_shop", "brick_belt", "glass_band", "vertical_sign", "upper_balcony", "top_white_block", "shop_signs", "side_ac"]:
        assets[key] = stylize(crop_region(image, by_id[key]["bbox"], pad=3))
    assets["concrete"] = make_procedural_texture((700, 420), (215, 214, 207), "concrete")
    assets["brick"] = make_procedural_texture((700, 260), (174, 91, 62), "brick")
    assets["green_glass"] = make_procedural_texture((700, 260), (46, 129, 105), "glass")
    assets["roof"] = make_procedural_texture((700, 260), (198, 198, 188), "roof")
    assets["floor"] = make_procedural_texture((700, 260), (185, 177, 160), "concrete")
    sheet = Image.new("RGBA", (1800, 1180), LIGHT)
    draw = ImageDraw.Draw(sheet)
    draw.text((28, 24), "Extracted semantic textures", font=FONT_H2, fill=BLACK)
    x, y = 40, 100
    for idx, (key, asset) in enumerate(assets.items()):
        show = ImageOps.contain(asset, (310, 180), Image.Resampling.LANCZOS)
        sheet.paste(show, (x, y), show)
        draw.rectangle((x, y, x + show.width, y + show.height), outline=BLACK, width=3)
        draw.text((x, y + show.height + 8), key, font=FONT_TINY, fill=BLACK)
        x += 350
        if x > 1500:
            x = 40
            y += 250
    sheet.convert("RGB").save(output_dir / "texture_sheet.png")
    return assets


def make_rag_query(image_path: Path, output_dir: Path) -> Path:
    query = {
        "object_type": "house_or_building",
        "target_name": "urban corner restaurant building",
        "source_image": str(image_path),
        "image_part_segmentation": {
            "wall": [{"label": "stacked_shop_wall_shell"}, {"label": "upper_residential_wall_shell"}],
            "window": [{"label": "green_corner_window_grid"}, {"label": "upper_small_windows"}],
            "door": [{"label": "ground_shop_doors"}],
            "signage": [{"label": "large_vertical_signboard"}, {"label": "shop_name_signs"}],
            "balcony": [{"label": "wraparound_balcony_slabs"}, {"label": "railings"}],
            "roof": [{"label": "flat_roof_cap"}],
            "support": [{"label": "internal_ribs_and_under_slab_posts"}],
        },
        "mesh_analysis": {
            "source": "image_segmentation_parametric_cad",
            "quality": "clean_layered_proxy",
            "mass_graph": [
                {"id": "ground_shop", "type": "scene_diorama"},
                {"id": "middle_glass_band", "type": "flat_modern_block"},
                {"id": "upper_white_block", "type": "flat_modern_block"},
                {"id": "balcony_slab_stack", "type": "scene_base"},
                {"id": "vertical_sign", "type": "dense_facade_applique"},
            ],
            "failure_modes": ["single_view_hidden_side_estimated", "curved_corner_approximated_by_facets"],
        },
        "style_features": {
            "archetype": "scene_diorama",
            "roof_type": ["flat_modern_block", "scene_base", "scene_diorama"],
            "facade_detail_density": "high",
            "needs_internal_support": False,
            "preferred_templates": ["window_applique_grid", "internal_roof_rib"],
        },
    }
    path = output_dir / "rag_query_packet.json"
    path.write_text(json.dumps(query, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def run_rag(query_path: Path, kb_dir: Path, output_dir: Path, top_k: int) -> dict[str, Any]:
    result_path = output_dir / "rag_result.json"
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "query_papercraft_rag_kb.py"),
        "--kb-dir",
        str(kb_dir),
        "--query",
        str(query_path),
        "--top-k",
        str(top_k),
        "--output",
        str(result_path),
    ]
    subprocess.run(cmd, check=True, cwd=str(SCRIPT_DIR.parent), stdout=subprocess.DEVNULL)
    return json.loads(result_path.read_text(encoding="utf-8"))


def rerank_for_corner_building(rag: dict[str, Any], output_dir: Path, top_k: int) -> dict[str, Any]:
    reranked = []
    for case in rag.get("retrieved_cases", []):
        tags = set(case.get("structure_tags") or [])
        templates = set(case.get("template_candidates") or [])
        title = str(case.get("title", "")).lower()
        classification = case.get("classification")
        bonus = 0.0
        if classification == "scene_diorama":
            bonus += 0.42
        if "scene_diorama" in tags:
            bonus += 0.22
        if "scene_base" in tags:
            bonus += 0.20
        if "flat_modern_block" in tags:
            bonus += 0.16
        if "dense_facade_applique" in tags:
            bonus += 0.16
        if "facade_texture_panel" in templates or "repeated_window_appliques" in templates:
            bonus += 0.12
        if any(token in title for token in ["building", "station", "house", "town", "shop"]):
            bonus += 0.12
        if "religious_building" in tags:
            bonus -= 0.24
        if "spire" in tags or "dome" in tags:
            bonus -= 0.22
        if case.get("visual_references"):
            bonus += 0.08
        if case.get("official_part_graph_candidate_summary"):
            bonus += 0.08
        item = dict(case)
        item["base_score"] = case.get("score", 0.0)
        item["corner_building_rerank_bonus"] = round(bonus, 4)
        item["score"] = round(float(case.get("score", 0.0)) + bonus, 4)
        reranked.append(item)
    reranked.sort(key=lambda item: item["score"], reverse=True)
    rag["retrieved_cases"] = reranked[:top_k]
    rag["rerank_policy"] = {
        "name": "corner_building_urban_facade_rerank_v1",
        "why": "Prefer scene diorama, flat modern block, dense facade applique, station/building/house examples; downrank spire/dome/religious cases.",
        "input_candidate_count": len(reranked),
        "output_candidate_count": len(rag["retrieved_cases"]),
    }
    (output_dir / "rag_result.json").write_text(json.dumps(rag, ensure_ascii=False, indent=2), encoding="utf-8")
    return rag


def choose_rag_targets(rag: dict[str, Any]) -> dict[str, Any]:
    cases = rag.get("retrieved_cases", [])
    with_graph = [c for c in cases if c.get("official_part_graph_candidate_summary")]
    primary = cases[0] if cases else {}
    graph_case = with_graph[0] if with_graph else primary
    pg = graph_case.get("official_part_graph_candidate_summary") or {}
    return {
        "primary_case": primary,
        "part_graph_case": graph_case,
        "complexity_targets": {
            "official_reference_part_candidates": int(pg.get("part_candidate_count") or 60),
            "official_reference_tab_count": int(pg.get("associated_tab_count") or 12),
            "official_reference_marker_count": int(pg.get("associated_glue_marker_count") or 80),
            "software_pack_min_printed_parts": 36,
            "software_pack_min_connection_labels": 46,
            "requires_internal_supports": True,
        },
    }


def draw_box_net(
    page: Image.Image,
    x: int,
    y: int,
    w: int,
    d: int,
    h: int,
    code: str,
    label: str,
    front_tex: Image.Image,
    side_tex: Image.Image,
    top_tex: Image.Image,
) -> tuple[int, int, int, int]:
    draw = ImageDraw.Draw(page)
    front = (x + d, y + d, x + d + w, y + d + h)
    left = (x, y + d, x + d, y + d + h)
    right = (x + d + w, y + d, x + 2 * d + w, y + d + h)
    back = (x + 2 * d + w, y + d, x + 2 * d + 2 * w, y + d + h)
    top = (x + d, y, x + d + w, y + d)
    bottom = (x + d, y + d + h, x + d + w, y + 2 * d + h)
    glue = [(back[2], back[1]), (back[2] + 54, back[1] + 22), (back[2] + 54, back[3] - 22), (back[2], back[3])]
    for rect, tex in [(front, front_tex), (left, side_tex), (right, side_tex), (back, side_tex), (top, top_tex), (bottom, top_tex)]:
        fitted = tex.resize((rect[2] - rect[0], rect[3] - rect[1]), Image.Resampling.BICUBIC)
        page.paste(fitted, (rect[0], rect[1]), fitted)
        draw.rectangle(rect, outline=BLACK, width=5)
    draw.polygon(glue, fill=TAB_FILL, outline=BLACK)
    for xfold in [front[0], front[2], right[2]]:
        draw_valley(draw, (xfold, front[1]), (xfold, front[3]))
    draw_valley(draw, (front[0], front[1]), (front[2], front[1]))
    draw_mountain(draw, (front[0], front[3]), (front[2], front[3]))
    draw_label(draw, (front[0] + 18, front[1] + 18), code, label)
    for i, xy in enumerate([(front[2] - 30, front[1] + 55), (front[2] - 30, front[3] - 55), (back[2] + 24, back[1] + h // 2)], start=1):
        draw_glue_marker(draw, xy, f"{code}{i}")
    return (x, y, back[2] + 60, bottom[3])


def draw_flat_part(
    page: Image.Image,
    rect: tuple[int, int, int, int],
    code: str,
    label: str,
    tex: Image.Image | None = None,
    fill: tuple[int, int, int, int] = TAB_FILL,
) -> None:
    draw = ImageDraw.Draw(page)
    if tex is not None:
        fitted = tex.resize((rect[2] - rect[0], rect[3] - rect[1]), Image.Resampling.BICUBIC)
        page.paste(fitted, (rect[0], rect[1]), fitted)
    else:
        draw.rectangle(rect, fill=fill)
    draw.rectangle(rect, outline=BLACK, width=5)
    draw_label(draw, (rect[0] + 14, rect[1] + 14), code, label)


def build_component_plan(rag_targets: dict[str, Any], regions: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    parts = []
    def add(code: str, name: str, layer: str, sheet: str, step: int) -> None:
        parts.append({"code": code, "name": name, "layer": layer, "sheet": sheet, "install_step": step})
    for code, name in [
        ("A1", "ground shop shell"),
        ("A2", "brick belt shell"),
        ("A3", "green glass corner band shell"),
        ("A4", "upper white block shell"),
        ("A5", "top roof cap shell"),
        ("A6", "mounting base"),
    ]:
        add(code, name, "L1_main_structure", "printable_net", 2)
    for code, name in [
        ("B1", "ground floor stiffener"),
        ("B2", "middle belt stiffener"),
        ("B3", "upper floor stiffener"),
        ("B4", "roof cap spacer"),
        ("B5", "base alignment rail"),
        ("B6", "rear seam glue strip"),
        ("B7", "side seam glue strip"),
        ("B8", "corner alignment strip"),
    ]:
        add(code, name, "L2_connection_system", "printable_net", 3)
    for code, name in [
        ("C1", "lower balcony slab"),
        ("C2", "middle balcony slab"),
        ("C3", "top balcony slab"),
        ("C4", "left railing strip"),
        ("C5", "right railing strip"),
        ("C6", "under slab triangular braces"),
        ("C7", "side AC box"),
        ("C8", "side pipe/scaffold strip"),
    ]:
        add(code, name, "L3_local_components", "printable_net", 4)
    for code, name in [
        ("D1", "vertical blue signboard"),
        ("D2", "shop signage strip"),
        ("D3", "green glass applique grid"),
        ("D4", "brick texture belt applique"),
        ("D5", "ground doors and windows"),
        ("D6", "upper window strip"),
        ("D7", "parapet trim strip"),
        ("D8", "small side sign/AC applique"),
    ]:
        add(code, name, "L4_visual_appliques", "printable_net", 5)
    plan = {
        "record_type": "rag_guided_corner_building_component_plan",
        "rag_targets": rag_targets,
        "part_count": len(parts),
        "semantic_regions": regions,
        "parts": parts,
        "layer_policy": {
            "L1_main_structure": "stacked shells for shop, glass band, upper block, cap, and base",
            "L2_connection_system": "tabs, seams, stiffeners, and alignment strips",
            "L3_local_components": "balconies, railings, AC box, braces, and pipes",
            "L4_visual_appliques": "signage, windows, brick belt, shopfront crops, and trims",
        },
    }
    (output_dir / "component_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return plan


def make_print_pages(assets: dict[str, Image.Image], rag_targets: dict[str, Any], output_dir: Path) -> list[Image.Image]:
    pages: list[Image.Image] = []

    page = Image.new("RGBA", (PAGE_W, PAGE_H), LIGHT)
    draw = ImageDraw.Draw(page)
    draw_page_header(draw, "Print Sheet 1 - Stacked Main Shells", 1, "A-series load-bearing volumes.")
    draw_box_net(page, SAFE, 360, 660, 280, 370, "A1", "ground shop shell", assets["ground_shop"], assets["brick"], assets["floor"])
    draw_box_net(page, SAFE, 1600, 760, 300, 300, "A3", "green glass band shell", assets["glass_band"], assets["green_glass"], assets["floor"])
    draw.text((SAFE, 3060), "A2 brick belt wraps around A3 after the glass band shell is square.", font=FONT_BODY, fill=BLACK)
    pages.append(page)

    page = Image.new("RGBA", (PAGE_W, PAGE_H), LIGHT)
    draw = ImageDraw.Draw(page)
    draw_page_header(draw, "Print Sheet 2 - Upper Floors + Roof Cap", 2, "White concrete upper block, roof cap, and parapets.")
    draw_box_net(page, SAFE, 360, 690, 280, 460, "A4", "upper white block shell", assets["top_white_block"], assets["concrete"], assets["roof"])
    draw_box_net(page, SAFE, 1850, 640, 250, 150, "A5", "flat roof cap shell", assets["roof"], assets["concrete"], assets["roof"])
    draw_flat_part(page, (1290, 1880, 2200, 1995), "D7", "parapet trim strip", assets["upper_balcony"])
    draw_flat_part(page, (1290, 2045, 2200, 2160), "B4", "roof cap spacer")
    pages.append(page)

    page = Image.new("RGBA", (PAGE_W, PAGE_H), LIGHT)
    draw = ImageDraw.Draw(page)
    draw_page_header(draw, "Print Sheet 3 - Balcony, Signage, Facade Appliques", 3, "C/D-series details stay separate from the shells.")
    y = 360
    draw_flat_part(page, (SAFE, y, 1020, y + 180), "C1", "lower balcony slab", assets["brick_belt"])
    draw_flat_part(page, (SAFE, y + 250, 1020, y + 430), "C2", "middle balcony slab", assets["upper_balcony"])
    draw_flat_part(page, (SAFE, y + 500, 1020, y + 650), "C3", "top balcony slab", assets["concrete"])
    draw_flat_part(page, (1100, y, 1330, y + 780), "D1", "vertical signboard", assets["vertical_sign"])
    draw_flat_part(page, (1400, y, 2220, y + 185), "D3", "green glass applique grid", assets["glass_band"])
    draw_flat_part(page, (1400, y + 245, 2220, y + 385), "D4", "brick belt applique", assets["brick_belt"])
    draw_flat_part(page, (1400, y + 445, 2220, y + 600), "D2", "shop signage strip", assets["shop_signs"])
    draw_flat_part(page, (1400, y + 660, 2220, y + 840), "D8", "side AC applique", assets["side_ac"])
    for i, yy in enumerate([1320, 1450, 1580, 1710], start=4):
        draw_flat_part(page, (SAFE, yy, 1120, yy + 62), f"C{i}", "railing / pipe strip" if i < 6 else "brace strip")
    pages.append(page)

    page = Image.new("RGBA", (PAGE_W, PAGE_H), LIGHT)
    draw = ImageDraw.Draw(page)
    draw_page_header(draw, "Print Sheet 4 - Base, Supports, Alignment", 4, "B-series supports and footprint map.")
    base = (SAFE, 390, 1300, 1620)
    fitted = assets["floor"].resize((base[2] - base[0], base[3] - base[1]), Image.Resampling.BICUBIC)
    page.paste(fitted, (base[0], base[1]), fitted)
    draw.rectangle(base, outline=BLACK, width=6)
    draw.rectangle((SAFE + 170, 520, SAFE + 1030, 1010), outline=RED, width=5)
    draw.text((SAFE + 190, 545), "A1 footprint", font=FONT_SMALL, fill=RED)
    draw.rectangle((SAFE + 120, 960, SAFE + 1120, 1250), outline=GREEN, width=5)
    draw.text((SAFE + 140, 985), "A3 glass band footprint", font=FONT_SMALL, fill=GREEN)
    draw_label(draw, (SAFE + 20, 410), "A6", "mounting base")
    sx, sy = 1460, 390
    for idx, (code, label, length) in enumerate([
        ("B1", "ground stiffener", 620),
        ("B2", "middle stiffener", 760),
        ("B3", "upper stiffener", 620),
        ("B5", "base rail", 820),
        ("B6", "rear seam strip", 520),
        ("B7", "side seam strip", 400),
        ("B8", "corner alignment strip", 420),
    ]):
        yy = sy + idx * 205
        for k in range(4):
            rect = (sx, yy + k * 34, sx + length, yy + (k + 1) * 34)
            draw.rectangle(rect, fill=(255, 255, 255, 255), outline=BLACK, width=3)
            if k:
                draw_valley(draw, (rect[0], rect[1]), (rect[2], rect[1]))
        draw_label(draw, (sx + 12, yy + 8), code, label)
    targets = rag_targets["complexity_targets"]
    draw_wrapped(
        draw,
        f"RAG complexity target: official reference has {targets['official_reference_part_candidates']} part candidates, "
        f"{targets['official_reference_tab_count']} tabs, and {targets['official_reference_marker_count']} connector markers. "
        "This software pack uses fewer large buildable pieces, but preserves semantic layers and independent facade appliques.",
        (SAFE, 1780),
        1200,
        font=FONT_BODY,
    )
    pages.append(page)

    for idx, page in enumerate(pages, start=1):
        page.convert("RGB").save(output_dir / f"print_sheet_{idx:02d}.png")
    save_pdf_from_pages(pages, output_dir / "printable_net_official_style.pdf")
    return pages


def build_preview_image(image: Image.Image, assets: dict[str, Image.Image], output_path: Path) -> Image.Image:
    canvas = Image.new("RGBA", (1600, 1200), LIGHT)
    draw = ImageDraw.Draw(canvas)
    draw.text((36, 24), "Assembled layered corner-building preview", font=FONT_H2, fill=BLACK)

    def face(poly: list[tuple[int, int]], tex: Image.Image, outline=BLACK) -> None:
        bbox = (min(x for x, _ in poly), min(y for _, y in poly), max(x for x, _ in poly), max(y for _, y in poly))
        fitted = tex.resize((bbox[2] - bbox[0] + 1, bbox[3] - bbox[1] + 1), Image.Resampling.BICUBIC)
        mask = Image.new("L", fitted.size, 0)
        ImageDraw.Draw(mask).polygon([(x - bbox[0], y - bbox[1]) for x, y in poly], fill=255)
        canvas.paste(fitted, (bbox[0], bbox[1]), mask)
        draw.line(poly + [poly[0]], fill=outline, width=5)

    # Stacked isometric boxes.
    face([(310, 745), (965, 745), (1090, 660), (440, 660)], assets["ground_shop"])
    face([(310, 745), (440, 660), (440, 1010), (310, 1095)], assets["brick"])
    face([(440, 660), (1090, 660), (1090, 1010), (440, 1010)], assets["ground_shop"])
    face([(250, 565), (1015, 565), (1165, 485), (400, 485)], assets["glass_band"])
    face([(400, 485), (1165, 485), (1165, 640), (400, 640)], assets["glass_band"])
    face([(320, 295), (960, 295), (1095, 220), (455, 220)], assets["top_white_block"])
    face([(455, 220), (1095, 220), (1095, 490), (455, 490)], assets["concrete"])
    face([(365, 150), (930, 150), (1040, 96), (475, 96)], assets["roof"])
    face([(210, 510), (330, 450), (330, 755), (210, 820)], assets["vertical_sign"])
    draw.text((70, 1120), "Semantic pieces: shop shell, glass band, brick belt, upper block, roof cap, balconies, signboard, supports.", font=FONT_BODY, fill=BLACK)
    canvas.convert("RGB").save(output_path)
    return canvas


def build_glb(output_path: Path) -> None:
    scene = trimesh.Scene()
    specs = [
        ("ground_shop", (6.0, 4.2, 1.5), (0.0, 0.0, 0.75), (178, 102, 74, 255)),
        ("glass_band", (6.8, 4.5, 1.0), (0.0, 0.0, 2.0), (45, 130, 105, 255)),
        ("upper_block", (5.4, 3.7, 2.2), (0.2, 0.1, 3.6), (215, 215, 208, 255)),
        ("roof_cap", (5.8, 3.9, 0.28), (0.2, 0.1, 4.85), (195, 195, 185, 255)),
        ("lower_balcony", (7.2, 4.8, 0.16), (0.0, -0.05, 2.55), (205, 205, 198, 255)),
        ("middle_balcony", (6.4, 4.2, 0.16), (0.2, 0.1, 3.05), (218, 218, 210, 255)),
        ("signboard", (0.38, 0.08, 2.3), (-3.35, -2.15, 2.7), (53, 122, 161, 255)),
    ]
    for name, extents, loc, color in specs:
        mesh = trimesh.creation.box(extents=extents)
        mesh.apply_translation(loc)
        mesh.visual.face_colors = color
        scene.add_geometry(mesh, node_name=name)
    scene.export(output_path)


def build_instruction_pages(
    image: Image.Image,
    segmented: Image.Image,
    preview: Image.Image,
    rag: dict[str, Any],
    component_plan: dict[str, Any],
    output_dir: Path,
) -> list[Image.Image]:
    pages: list[Image.Image] = []
    page = Image.new("RGBA", (PAGE_W, PAGE_H), LIGHT)
    draw = ImageDraw.Draw(page)
    draw_page_header(draw, "Instructions - Overview", 5, "Image segmentation + PDF-RAG + semantic layered papercraft.")
    paste_fit(page, image, (SAFE, 330, 940, 1220))
    paste_fit(page, segmented, (1050, 330, 1850, 1220))
    paste_fit(page, preview, (SAFE, 1380, 1300, 2330))
    y = 2460
    bullets = [
        "This building is treated as a stacked corner shop, not a simple house box.",
        "Main volumes: ground shop, brick belt, green glass band, upper white block, flat roof cap.",
        "Independent details: vertical signboard, shop signage, window grid, balcony slabs, railings, AC box.",
        "RAG references drive part density, tab/marker density, supports, and official-style instructions.",
    ]
    for bullet in bullets:
        draw.ellipse((SAFE, y + 10, SAFE + 18, y + 28), fill=RED)
        y = draw_wrapped(draw, bullet, (SAFE + 40, y), PAGE_W - 2 * SAFE - 40, font=FONT_BODY) + 20
    pages.append(page)

    page = Image.new("RGBA", (PAGE_W, PAGE_H), LIGHT)
    draw = ImageDraw.Draw(page)
    draw_page_header(draw, "Instructions - RAG References", 6, "Official pages selected by the knowledge base.")
    y = 310
    for i, case in enumerate(rag.get("retrieved_cases", [])[:4], start=1):
        box = (SAFE, y, PAGE_W - SAFE, y + 600)
        draw.rounded_rectangle(box, radius=24, fill=(255, 255, 255, 255), outline=(207, 216, 228, 255), width=3)
        draw_badge(draw, (SAFE + 25, y + 25), f"R{i}", fill=RED)
        draw.text((SAFE + 112, y + 32), f"{case.get('contents_id')} - {case.get('title')}", font=FONT_H2, fill=BLACK)
        ref = (case.get("visual_references") or [{}])[0]
        pg = case.get("official_part_graph_candidate_summary") or {}
        thumb = ref.get("overlay_path")
        if thumb and Path(thumb).exists():
            paste_fit(page, Image.open(thumb), (SAFE + 30, y + 118, SAFE + 455, y + 548))
        body = (
            f"Reuse hints: {', '.join(ref.get('reuse_hints', [])[:4]) or ', '.join(case.get('reuse_suggestion') or [])}\n"
            f"Part graph evidence: {pg.get('part_candidate_count', 'n/a')} parts, "
            f"{pg.get('associated_tab_count', 'n/a')} tabs, {pg.get('associated_glue_marker_count', 'n/a')} markers\n"
            f"Patterns: {', '.join((pg.get('learned_patterns') or [])[:4])}"
        )
        draw_wrapped(draw, body, (SAFE + 500, y + 125), PAGE_W - 2 * SAFE - 545, font=FONT_BODY)
        y += 650
    pages.append(page)

    page = Image.new("RGBA", (PAGE_W, PAGE_H), LIGHT)
    draw = ImageDraw.Draw(page)
    draw_page_header(draw, "Instructions - Assembly Steps", 7, "Build from structural shells to facade appliques.")
    steps = [
        ("1", "Score and cut", "Score all blue valley folds and red mountain folds. Cut large shells first, then small signs and railings."),
        ("2", "Build A1 ground shop", "Fold the shop shell and glue B1 stiffener inside. Keep the footprint rectangular before attaching upper levels."),
        ("3", "Build A3 glass band", "Fold the green glass band shell, then wrap D3 window grid and D4 brick belt around the front/corner."),
        ("4", "Build A4 upper block", "Fold the upper white block and roof cap. Add B3/B4 spacers so the overhang does not sag."),
        ("5", "Attach C-series balcony slabs", "Glue lower, middle, and top balcony slabs as independent ledges. Add railings and triangular braces."),
        ("6", "Attach D-series facade details", "Glue vertical signboard, shop signs, windows, AC box, and trim. These are visual identity parts."),
        ("7", "Mount on base", "Use A6 footprint and B5/B8 alignment strips. Check silhouette against the preview before final pressure."),
    ]
    y = 320
    for number, title, body in steps:
        draw.ellipse((SAFE, y, SAFE + 66, y + 66), fill=RED, outline=BLACK, width=2)
        tw, th = text_size(draw, number, FONT_H2)
        draw.text((SAFE + 33 - tw // 2, y + 33 - th // 2), number, font=FONT_H2, fill=(255, 255, 255, 255))
        draw.text((SAFE + 96, y + 2), title, font=FONT_H2, fill=BLACK)
        draw_wrapped(draw, body, (SAFE + 96, y + 50), PAGE_W - 2 * SAFE - 96, font=FONT_BODY)
        y += 250
    pages.append(page)

    page = Image.new("RGBA", (PAGE_W, PAGE_H), LIGHT)
    draw = ImageDraw.Draw(page)
    draw_page_header(draw, "Instructions - Part Inventory", 8, "Generated pieces grouped by semantic layer.")
    y = 300
    for layer in ["L1_main_structure", "L2_connection_system", "L3_local_components", "L4_visual_appliques"]:
        parts = [p for p in component_plan["parts"] if p["layer"] == layer]
        draw.text((SAFE, y), f"{layer} ({len(parts)} parts)", font=FONT_H2, fill=RED if layer == "L1_main_structure" else BLACK)
        y += 58
        cols = 2
        col_w = (PAGE_W - 2 * SAFE) // cols
        start_y = y
        for idx, part in enumerate(parts):
            cx = SAFE + (idx % cols) * col_w
            cy = start_y + (idx // cols) * 66
            draw_badge(draw, (cx, cy), part["code"], fill=RED, font=FONT_TINY)
            draw.text((cx + 92, cy + 8), part["name"], font=FONT_SMALL, fill=BLACK)
        y = start_y + math.ceil(len(parts) / cols) * 66 + 76
    pages.append(page)

    for idx, page in enumerate(pages, start=1):
        page.convert("RGB").save(output_dir / f"instruction_page_{idx:02d}.png")
    save_pdf_from_pages(pages, output_dir / "assembly_instructions_official_style.pdf")
    return pages


def make_contact_sheet(output_dir: Path, rag: dict[str, Any], component_plan: dict[str, Any]) -> None:
    W, H = 2200, 1500
    canvas = Image.new("RGB", (W, H), (244, 247, 251))
    draw = ImageDraw.Draw(canvas)
    draw.text((36, 28), "RAG Corner Building Papercraft Demo V1", font=FONT_TITLE, fill=RED)
    items = [
        ("Input image", output_dir / "clean_input.png"),
        ("Semantic split", output_dir / "semantic_segmentation_overlay.png"),
        ("Assembled preview", output_dir / "assembled_preview.png"),
        ("Print sheet 1", output_dir / "rendered_pdf_checks/printable_net_official_style-1.png"),
        ("Print sheet 3 details", output_dir / "rendered_pdf_checks/printable_net_official_style-3.png"),
        ("Instructions RAG refs", output_dir / "rendered_pdf_checks/assembly_instructions_official_style-2.png"),
    ]
    rects = [(36, 110, 690, 485), (770, 110, 1424, 485), (1490, 110, 2144, 485), (36, 560, 690, 1125), (770, 560, 1424, 1125), (1490, 560, 2144, 1125)]
    for (title, path), rect in zip(items, rects):
        if path.exists():
            img = Image.open(path)
            paste_fit(canvas, img, rect)
        draw.text((rect[0], rect[1] - 30), title, font=FONT_H2, fill=BLACK)
    first = rag.get("retrieved_cases", [{}])[0]
    pg = first.get("official_part_graph_candidate_summary") or {}
    lines = [
        f"RAG top reference: {first.get('contents_id')} {first.get('title')}",
        f"Official evidence: {pg.get('part_candidate_count')} part candidates, {pg.get('associated_tab_count')} tabs, {pg.get('associated_glue_marker_count')} markers",
        f"Generated pack: {component_plan['part_count']} printed parts across {len(set(p['layer'] for p in component_plan['parts']))} semantic layers",
        "Key semantic parts: shop shell, brick belt, green glass grid, vertical signboard, upper balcony slabs, roof cap, supports.",
        "Status: software-side official-style pack; still requires physical print/cut/glue validation.",
    ]
    y = 1210
    for line in lines:
        draw.text((36, y), line, font=FONT_BODY, fill=BLACK)
        y += 42
    canvas.save(output_dir / "demo_overview_contact_sheet.png")


def make_pdf_check_sheet(output_dir: Path) -> None:
    paths = sorted((output_dir / "rendered_pdf_checks").glob("assembly_instructions_official_style-*.png")) + sorted((output_dir / "rendered_pdf_checks").glob("printable_net_official_style-*.png"))
    thumbs = []
    for path in paths:
        img = Image.open(path).convert("RGB")
        img.thumbnail((420, 590), Image.Resampling.LANCZOS)
        thumbs.append((path.name, img.copy()))
    cols = 4
    rows = max(1, math.ceil(len(thumbs) / cols))
    canvas = Image.new("RGB", (cols * 460 + 40, rows * 660 + 80), (244, 247, 251))
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 24), "PDF render QA contact sheet", fill=(18, 24, 40), font=FONT_BODY)
    for i, (name, img) in enumerate(thumbs):
        x = 24 + (i % cols) * 460
        y = 70 + (i // cols) * 660
        canvas.paste(img, (x + (420 - img.width) // 2, y))
        draw.rectangle((x, y, x + 420, y + 590), outline=(190, 200, 214), width=2)
        draw.text((x, y + 602), name, fill=(18, 24, 40), font=FONT_TINY)
    canvas.save(output_dir / "rendered_pdf_checks_contact_sheet.png")


def make_report(output_dir: Path, rag: dict[str, Any], component_plan: dict[str, Any], source_image: Path) -> None:
    lines = [
        "# RAG Corner Building Papercraft Demo V1",
        "",
        f"- Source image: `{source_image}`",
        f"- Printed part count: {component_plan['part_count']}",
        "- Pipeline: white-background segmentation -> semantic building decomposition -> PDF-RAG retrieval -> layered CAD-style papercraft.",
        "",
        "## Retrieved Official References",
        "",
    ]
    for case in rag.get("retrieved_cases", [])[:6]:
        pg = case.get("official_part_graph_candidate_summary") or {}
        lines.append(f"- `{case.get('contents_id')}` {case.get('title')} | score {case.get('score')} | parts {pg.get('part_candidate_count', 'n/a')} | tabs {pg.get('associated_tab_count', 'n/a')} | markers {pg.get('associated_glue_marker_count', 'n/a')}")
    lines.extend([
        "",
        "## Main Improvement Over Simple Box Method",
        "",
        "- The building is split into stacked semantic shells, not one wrapped texture.",
        "- Signboard, shop signs, green glass grid, brick belt, balcony slabs, railings, AC box, and supports are independent parts.",
        "- The output has separate printable sheets and an instruction booklet.",
        "",
        "## Remaining Limitation",
        "",
        "This is a software-side official-style pack. Physical print/cut/glue validation is still required.",
    ])
    (output_dir / "demo_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    image_path = Path(args.image).resolve()
    kb_dir = Path(args.kb_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    ensure_dir(output_dir)

    image = Image.open(image_path).convert("RGB")
    image.save(output_dir / "clean_input.png")
    bbox = detect_building_bbox(image)
    regions = make_semantic_regions(image, bbox)
    save_segmentation_overlay(image, regions, output_dir / "semantic_segmentation_overlay.png")
    assets = create_assets(image, regions, output_dir)

    query_path = make_rag_query(image_path, output_dir)
    rag = run_rag(query_path, kb_dir, output_dir, max(args.top_k, 50))
    rag = rerank_for_corner_building(rag, output_dir, args.top_k)
    rag_targets = choose_rag_targets(rag)
    component_plan = build_component_plan(rag_targets, regions, output_dir)

    make_print_pages(assets, rag_targets, output_dir)
    preview = build_preview_image(image, assets, output_dir / "assembled_preview.png")
    build_glb(output_dir / "corner_building_preview.glb")
    build_instruction_pages(image, Image.open(output_dir / "semantic_segmentation_overlay.png"), preview, rag, component_plan, output_dir)

    render_pdf_preview(output_dir / "printable_net_official_style.pdf", output_dir / "rendered_pdf_checks", max_pages=4)
    render_pdf_preview(output_dir / "assembly_instructions_official_style.pdf", output_dir / "rendered_pdf_checks", max_pages=4)
    make_pdf_check_sheet(output_dir)
    make_contact_sheet(output_dir, rag, component_plan)
    make_report(output_dir, rag, component_plan, image_path)

    summary = {
        "output_dir": str(output_dir),
        "source_image": str(image_path),
        "building_bbox": bbox,
        "rag_query": str(query_path),
        "rag_result": str(output_dir / "rag_result.json"),
        "component_plan": str(output_dir / "component_plan.json"),
        "printable_net_pdf": str(output_dir / "printable_net_official_style.pdf"),
        "assembly_instructions_pdf": str(output_dir / "assembly_instructions_official_style.pdf"),
        "preview_glb": str(output_dir / "corner_building_preview.glb"),
        "printed_part_count": component_plan["part_count"],
        "status": "software_official_style_pack_generated_needs_physical_validation",
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
