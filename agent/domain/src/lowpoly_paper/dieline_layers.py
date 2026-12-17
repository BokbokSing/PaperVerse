from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from .fabrication_profiles import get_fabrication_profile
from .registries import dieline_layer_registry

Point = tuple[float, float]


def build_dieline_graph(
    pattern_graph: dict[str, Any],
    profile_id: str | None = None,
) -> dict[str, Any]:
    layers = dieline_layer_registry()
    profile = get_fabrication_profile(profile_id or pattern_graph.get("fabrication_profile"))
    paths = []
    labels = []
    for path_index, item in enumerate(pattern_graph.get("dielines", []), 1):
        layer_id = item["layer"]
        if layer_id not in layers:
            raise ValueError(f"dieline references unknown layer {layer_id!r}")
        paths.append({
            "id": item.get("id", f"DL{path_index:03d}"),
            "layer": layer_id,
            "operation": layers[layer_id]["operation"],
            "owner_pattern_id": pattern_graph["pattern_id"],
            "owner_part_id": item.get("part_id", ""),
            "points": _points(item["points"]),
            "closed": bool(item.get("closed", False)),
            "connector_role": item.get("connector_role", "none"),
            "visible_in_final_art": layer_id == "texture_print",
            "fill": item.get("fill", ""),
            "stroke": item.get("stroke", ""),
            "opacity": item.get("opacity", ""),
            "texture_source": item.get("texture_source", ""),
        })
    for label_index, item in enumerate(pattern_graph.get("labels", []), 1):
        labels.append({
            "id": item.get("id", f"LB{label_index:03d}"),
            "text": item["text"],
            "x": float(item["x"]),
            "y": float(item["y"]),
            "layer": item.get("layer", "label"),
            "part_id": item.get("part_id", ""),
        })
    used_layers = sorted({path["layer"] for path in paths} | {label["layer"] for label in labels})
    graph = {
        "stage": "dieline_graph",
        "pattern_id": pattern_graph["pattern_id"],
        "fabrication_profile": profile["id"],
        "paper_size": pattern_graph.get("paper_size", {"width_mm": 210, "height_mm": 297}),
        "paths": paths,
        "labels": labels,
        "used_layers": used_layers,
        "layer_styles": {layer_id: layers[layer_id] for layer_id in used_layers},
        "qa": validate_dieline_graph(paths, labels, profile),
    }
    return graph


def write_dieline_graph(
    pattern_graph: dict[str, Any],
    path: Path,
    profile_id: str | None = None,
) -> dict[str, Any]:
    graph = build_dieline_graph(pattern_graph, profile_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    return graph


def write_dieline_svg(graph: dict[str, Any], path: Path) -> None:
    paper = graph.get("paper_size", {"width_mm": 210, "height_mm": 297})
    width = float(paper.get("width_mm", 210))
    height = float(paper.get("height_mm", 297))
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}mm" height="{height}mm" viewBox="0 0 {width} {height}">',
        "<style>",
        _svg_style(graph),
        "</style>",
        f'<rect x="0" y="0" width="{width:.3f}" height="{height:.3f}" fill="#fff" stroke="#c8d2d7" stroke-width=".25"/>',
        f'<text class="label" x="8" y="8">{escape(graph["pattern_id"])} / {escape(graph["fabrication_profile"])}</text>',
    ]
    for item in graph.get("paths", []):
        lines.append(_svg_path(item))
    for item in graph.get("labels", []):
        lines.append(
            f'<text class="label" x="{item["x"]:.3f}" y="{item["y"]:.3f}">{escape(str(item["text"]))}</text>'
        )
    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def validate_dieline_graph(paths: list[dict[str, Any]], labels: list[dict[str, Any]], profile: dict[str, Any]) -> dict[str, Any]:
    issues: list[str] = []
    used_layers = {item["layer"] for item in paths} | {item["layer"] for item in labels}
    for layer in profile.get("required_layers", []):
        if layer not in used_layers:
            issues.append(f"required layer {layer} is not used")
    if "construction" in used_layers and profile["id"] == "laser_cut":
        issues.append("construction layer must not be sent to laser cut output")
    if not labels:
        issues.append("dieline has no labels")
    outer_paths = [item for item in paths if item["layer"] == "outer_cut"]
    if not outer_paths:
        issues.append("dieline has no outer cut path")
    return {
        "ok": not issues,
        "issues": issues,
        "path_count": len(paths),
        "label_count": len(labels),
        "used_layers": sorted(used_layers),
    }


def _points(points: list[list[float]] | list[tuple[float, float]]) -> list[list[float]]:
    return [[round(float(x), 3), round(float(y), 3)] for x, y in points]


def _svg_style(graph: dict[str, Any]) -> str:
    chunks = [
        ".label{font:4px sans-serif;font-weight:700;fill:#111;stroke:#fff;stroke-width:1;paint-order:stroke}",
    ]
    for layer_id, layer in graph.get("layer_styles", {}).items():
        style = layer.get("manual_style", {})
        dash = style.get("dasharray", "")
        dash_attr = f"stroke-dasharray:{dash};" if dash else ""
        chunks.append(
            f".{_css(layer_id)}{{fill:none;stroke:{style.get('stroke', '#111')};stroke-width:{style.get('width_mm', 0.25)};{dash_attr}}}"
        )
    return "\n".join(chunks)


def _svg_path(item: dict[str, Any]) -> str:
    points = item["points"]
    if not points:
        return ""
    commands = [f"M {points[0][0]:.3f} {points[0][1]:.3f}"]
    commands.extend(f"L {x:.3f} {y:.3f}" for x, y in points[1:])
    if item.get("closed"):
        commands.append("Z")
    style = []
    if item.get("fill"):
        style.append(f'fill:{escape(str(item["fill"]))}')
    if item.get("stroke"):
        style.append(f'stroke:{escape(str(item["stroke"]))}')
    if item.get("opacity") not in {"", None}:
        style.append(f'opacity:{float(item["opacity"]):.3f}')
    inline_style = f' style="{";".join(style)}"' if style else ""
    return f'<path class="{_css(item["layer"])}" d="{" ".join(commands)}"{inline_style}/>'


def _css(layer_id: str) -> str:
    return "layer-" + layer_id.replace("_", "-")
