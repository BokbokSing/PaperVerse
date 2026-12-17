from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from .registries import ROOT


class TextureTransferError(RuntimeError):
    pass


def apply_front_texture_transfer(
    pattern_graph: dict[str, Any],
    metadata: dict[str, Any],
    object_dir: Path | str,
    reports_dir: Path | str,
) -> dict[str, Any]:
    object_dir = Path(object_dir)
    reports_dir = Path(reports_dir)
    front_image = _view_path(metadata, object_dir, "front")
    front_mask = _mask_path(metadata, object_dir, "front")
    if not front_image or not front_image.exists() or not front_mask or not front_mask.exists():
        report = _missing_report(pattern_graph, front_image, front_mask)
        _write_report(reports_dir, report)
        pattern_graph["texture_transfer"] = report
        return report

    image = Image.open(front_image).convert("RGB")
    mask = Image.open(front_mask).convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size)
    samples = _masked_samples(image, mask)
    if not samples:
        report = _missing_report(pattern_graph, front_image, front_mask, status="no_mask_samples")
        _write_report(reports_dir, report)
        pattern_graph["texture_transfer"] = report
        return report

    palette = _palette(samples)
    materials = _part_materials(pattern_graph, palette)
    applied_paths = _apply_to_pattern_graph(pattern_graph, palette, materials)
    feature_overlays = _add_feature_overlays(pattern_graph, palette)
    report = {
        "schema_version": "v1",
        "stage": "dieline_texture_transfer",
        "status": "succeeded",
        "algorithm": "front-mask-palette-feature-transfer-v1",
        "source_image": _display_path(front_image),
        "source_mask": _display_path(front_mask),
        "sample_count": len(samples),
        "policy": "Texture/front visible features are transferred to dieline print layers; they do not define 3D volume.",
        "palette": palette,
        "part_materials": materials,
        "applied_texture_path_count": applied_paths,
        "feature_overlay_count": feature_overlays,
        "can_claim_texture_transfer": True,
        "can_claim_uv_bake": False,
    }
    _write_report(reports_dir, report)
    pattern_graph["texture_transfer"] = report
    return report


def _apply_to_pattern_graph(
    pattern_graph: dict[str, Any],
    palette: dict[str, str],
    materials: dict[str, dict[str, str]],
) -> int:
    count = 0
    for item in pattern_graph.get("dielines", []):
        if item.get("layer") != "texture_print":
            continue
        part_id = str(item.get("part_id") or "")
        material = _material_for_part(part_id, materials)
        item["fill"] = material["fill"]
        item["stroke"] = material.get("stroke", palette["accent"])
        item["opacity"] = 0.78
        item["texture_source"] = "front_view_palette_transfer"
        count += 1
    return count


def _add_feature_overlays(pattern_graph: dict[str, Any], palette: dict[str, str]) -> int:
    pattern_id = str(pattern_graph.get("pattern_id", ""))
    if pattern_id not in {"gore_ellipsoid", "teardrop_panel_shell", "gore_ball_with_caps"}:
        return 0
    body_part = "body_gores" if pattern_id == "gore_ellipsoid" else "body_panels"
    if pattern_id == "gore_ball_with_caps":
        body_part = "gore_panels"
    overlays = [
        ("front_feature_shadow_1", 74.0, 112.0, 3.2),
        ("front_feature_highlight_1", 128.0, 96.0, 2.8),
    ]
    for overlay_id, cx, cy, r in overlays:
        pattern_graph.setdefault("dielines", []).append({
            "id": overlay_id,
            "part_id": body_part,
            "layer": "texture_print",
            "points": _diamond(cx, cy, r),
            "closed": True,
            "fill": palette["dark"] if "shadow" in overlay_id else palette["highlight"],
            "stroke": palette["accent"],
            "opacity": 0.82,
            "connector_role": "texture_feature",
            "texture_source": "front_view_feature_overlay",
        })
    return len(overlays)


def _part_materials(pattern_graph: dict[str, Any], palette: dict[str, str]) -> dict[str, dict[str, str]]:
    materials: dict[str, dict[str, str]] = {}
    for part in pattern_graph.get("parts", []):
        part_id = str(part.get("id", ""))
        role = str(part.get("role", ""))
        fill = palette["dominant"]
        if "leaf" in part_id or role in {"flat_detail", "crown"}:
            fill = palette.get("green") or "#2f7d3a"
        elif "stem" in part_id or role == "insert":
            fill = palette["dark"]
        elif role == "cap":
            fill = palette["secondary"]
        materials[part_id] = {"fill": fill, "stroke": palette["accent"]}
    return materials


def _material_for_part(part_id: str, materials: dict[str, dict[str, str]]) -> dict[str, str]:
    if part_id in materials:
        return materials[part_id]
    for key, value in materials.items():
        if key and (key in part_id or part_id in key):
            return value
    return next(iter(materials.values()), {"fill": "#d66b4f", "stroke": "#7f2c1d"})


def _palette(samples: list[tuple[int, int, int]]) -> dict[str, str]:
    buckets: dict[tuple[int, int, int], int] = {}
    greens: dict[tuple[int, int, int], int] = {}
    dark: tuple[int, int, int] | None = None
    light: tuple[int, int, int] | None = None
    for r, g, b in samples:
        bucket = (round(r / 32) * 32, round(g / 32) * 32, round(b / 32) * 32)
        buckets[bucket] = buckets.get(bucket, 0) + 1
        if g > r * 1.05 and g > b * 1.05:
            greens[bucket] = greens.get(bucket, 0) + 1
        luminance = r * 0.299 + g * 0.587 + b * 0.114
        if dark is None or luminance < dark[0] * 0.299 + dark[1] * 0.587 + dark[2] * 0.114:
            dark = (r, g, b)
        if light is None or luminance > light[0] * 0.299 + light[1] * 0.587 + light[2] * 0.114:
            light = (r, g, b)
    dominant = max(buckets, key=buckets.get)
    sorted_buckets = sorted(buckets, key=buckets.get, reverse=True)
    secondary = sorted_buckets[1] if len(sorted_buckets) > 1 else dominant
    green = max(greens, key=greens.get) if greens else None
    return {
        "dominant": _hex(dominant),
        "secondary": _hex(secondary),
        "dark": _hex(dark or dominant),
        "highlight": _hex(light or dominant),
        "accent": _hex(_mix(dominant, dark or dominant, 0.45)),
        "green": _hex(green) if green else "",
    }


def _masked_samples(image: Image.Image, mask: Image.Image) -> list[tuple[int, int, int]]:
    pixels = image.load()
    mask_pixels = mask.load()
    samples: list[tuple[int, int, int]] = []
    step = max(1, int(max(image.width, image.height) / 180))
    for y in range(0, image.height, step):
        for x in range(0, image.width, step):
            if mask_pixels[x, y] > 16:
                r, g, b = pixels[x, y]
                if r > 245 and g > 245 and b > 245:
                    continue
                samples.append((int(r), int(g), int(b)))
    return samples


def _missing_report(
    pattern_graph: dict[str, Any],
    front_image: Path | None,
    front_mask: Path | None,
    *,
    status: str = "missing_front_view_or_mask",
) -> dict[str, Any]:
    return {
        "schema_version": "v1",
        "stage": "dieline_texture_transfer",
        "status": status,
        "pattern_id": pattern_graph.get("pattern_id", ""),
        "source_image": _display_path(front_image) if front_image else "",
        "source_mask": _display_path(front_mask) if front_mask else "",
        "can_claim_texture_transfer": False,
        "can_claim_uv_bake": False,
        "palette": {},
        "part_materials": {},
        "applied_texture_path_count": 0,
        "feature_overlay_count": 0,
    }


def _view_path(metadata: dict[str, Any], object_dir: Path, label: str) -> Path | None:
    for item in metadata.get("views", []):
        if item.get("label") == label and item.get("path"):
            return _resolve_path(object_dir, str(item["path"]))
    return None


def _mask_path(metadata: dict[str, Any], object_dir: Path, label: str) -> Path | None:
    for item in metadata.get("masks", []):
        if item.get("label") == label and item.get("path"):
            return _resolve_path(object_dir, str(item["path"]))
    return None


def _resolve_path(object_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    direct = object_dir / path
    if direct.exists():
        return direct
    return ROOT / path


def _diamond(cx: float, cy: float, r: float) -> list[list[float]]:
    return [[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]]


def _hex(rgb: tuple[int, int, int] | str) -> str:
    if isinstance(rgb, str):
        return rgb
    r, g, b = rgb
    return f"#{_byte(r):02x}{_byte(g):02x}{_byte(b):02x}"


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(a[i] * (1.0 - t) + b[i] * t) for i in range(3))


def _byte(value: int | float) -> int:
    return max(0, min(255, int(round(value))))


def _write_report(reports_dir: Path, report: dict[str, Any]) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "dieline_texture_transfer_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _display_path(path: Path | None) -> str:
    if not path:
        return ""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()
