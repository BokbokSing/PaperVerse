from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

from .unfold import Page2D, Path2D, Text2D, UnfoldResult


def export_svg(result: UnfoldResult, path: Path) -> None:
    gap = 20.0
    width = sum(page.width for page in result.pages) + gap * max(0, len(result.pages) - 1)
    height = max(page.height for page in result.pages)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}mm" height="{height}mm" viewBox="0 0 {width} {height}">',
        "<defs>",
        '<marker id="tab-arrow-head" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="4" markerHeight="4" orient="auto-start-reverse">',
        '<path d="M0,0 L6,3 L0,6 Z" fill="#0f766e"/>',
        "</marker>",
        "</defs>",
        "<style>",
        ".cut{fill:none;stroke:#172026;stroke-width:.38}",
        ".mountain{fill:none;stroke:#d12b3f;stroke-width:.3;stroke-dasharray:4 2 1 2}",
        ".valley{fill:none;stroke:#2166c2;stroke-width:.3;stroke-dasharray:2 2}",
        ".tab{fill:#e7ecef;stroke:#7d8990;stroke-width:.25}",
        ".tab-arrow{fill:none;stroke:#0f766e;stroke-width:.35;marker-end:url(#tab-arrow-head)}",
        ".edge-label{font:4.4px sans-serif;font-weight:700;fill:#111;stroke:#fff;stroke-width:1.35;paint-order:stroke;text-anchor:middle;dominant-baseline:middle}",
        ".part-label{font:6px sans-serif;font-weight:800;fill:#0b5f59;stroke:#fff;stroke-width:1.5;paint-order:stroke;text-anchor:start;dominant-baseline:hanging}",
        ".page-label{font:5px sans-serif;font-weight:700;fill:#172026}",
        ".legend-text{font:3.2px sans-serif;fill:#60717a}",
        "</style>",
    ]
    offset = 0.0
    for page_index, page in enumerate(result.pages, 1):
        lines.append(f'<rect x="{offset:.3f}" y="0" width="{page.width:.3f}" height="{page.height:.3f}" fill="none" stroke="#c8d2d7" stroke-width=".25"/>')
        lines.extend(_svg_page_legend(offset, page, page_index))
        for item in page.paths:
            lines.append(_svg_path(_offset_path(item, offset, 0.0)))
        for item in page.texts:
            lines.append(_svg_text(Text2D(item.text, item.x + offset, item.y, item.kind)))
        offset += page.width + gap
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def export_multi_svg(result: UnfoldResult, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    for idx, page in enumerate(result.pages, 1):
        files.append(folder / f"layout_page_{idx}.svg")
        single = UnfoldResult([page], result.stats)
        export_svg(single, files[-1])
    return files


def export_dxf(result: UnfoldResult, path: Path) -> None:
    lines = ["0", "SECTION", "2", "ENTITIES"]
    for page_index, page in enumerate(result.pages):
        offset_x = page_index * (page.width + 20)
        for item in page.paths:
            layer = item.kind.upper()
            points = item.points
            if item.kind == "tab" and len(points) > 2:
                closed = points + [points[0]]
            else:
                closed = points
            for a, b in zip(closed, closed[1:]):
                lines.extend([
                    "0",
                    "LINE",
                    "8",
                    layer,
                    "10",
                    f"{a[0] + offset_x:.4f}",
                    "20",
                    f"{a[1]:.4f}",
                    "30",
                    "0",
                    "11",
                    f"{b[0] + offset_x:.4f}",
                    "21",
                    f"{b[1]:.4f}",
                    "31",
                    "0",
                ])
    lines.extend(["0", "ENDSEC", "0", "EOF"])
    path.write_text("\n".join(lines), encoding="ascii")


def export_pdf(result: UnfoldResult, path: Path) -> None:
    objects = []
    page_object_numbers = [4 + idx * 2 for idx in range(len(result.pages))]
    kids = " ".join(f"{number} 0 R" for number in page_object_numbers)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(result.pages)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for idx, page in enumerate(result.pages):
        stream_obj_number = 5 + idx * 2
        stream = _pdf_page_stream(page, idx + 1)
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page.width:.3f} {page.height:.3f}] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {stream_obj_number} 0 R >>"
            ).encode("ascii")
        )
        objects.append(b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream")
    _write_pdf(path, objects)


def _pdf_page_stream(page: Page2D, page_index: int) -> bytes:
    commands = _pdf_page_legend(page, page_index)
    for item in page.paths:
        if item.kind == "tab":
            pts = item.points
            if not pts:
                continue
            commands.append("0.91 0.93 0.94 rg")
            commands.append(f"{pts[0][0]:.3f} {page.height - pts[0][1]:.3f} m")
            for point in pts[1:]:
                commands.append(f"{point[0]:.3f} {page.height - point[1]:.3f} l")
            commands.append("h f")
        width = "0.35" if item.kind == "cut" else "0.25"
        commands.append(_pdf_stroke_color(item.kind))
        commands.append(f"{width} w")
        if item.kind == "mountain":
            commands.append("[4 2 1 2] 0 d")
        elif item.kind == "valley":
            commands.append("[2 2] 0 d")
        else:
            commands.append("[] 0 d")
        pts = item.points
        if len(pts) == 2:
            commands.append(f"{pts[0][0]:.3f} {page.height - pts[0][1]:.3f} m {pts[1][0]:.3f} {page.height - pts[1][1]:.3f} l S")
        elif len(pts) > 2:
            commands.append(f"{pts[0][0]:.3f} {page.height - pts[0][1]:.3f} m")
            for point in pts[1:]:
                commands.append(f"{point[0]:.3f} {page.height - point[1]:.3f} l")
            commands.append("h S")
    for item in page.texts:
        commands.append("0.04 0.37 0.35 rg" if item.kind == "part-label" else "0 0 0 rg")
        font_size = "7" if item.kind == "part-label" else "4.5"
        commands.append(f"BT /F1 {font_size} Tf {item.x:.3f} {page.height - item.y:.3f} Td ({_pdf_escape_text(item.text)}) Tj ET")
    return "\n".join(commands).encode("ascii")


def export_report(result: UnfoldResult, path: Path) -> None:
    path.write_text(json.dumps(result.stats, ensure_ascii=False, indent=2), encoding="utf-8")


def export_assembly_index(result: UnfoldResult, path: Path) -> dict:
    index = build_assembly_index(result)
    path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return index


def build_assembly_index(result: UnfoldResult) -> dict:
    parts = []
    glue_locations: dict[str, list[dict]] = {}
    for page_index, page in enumerate(result.pages, 1):
        for text in page.texts:
            if text.text.startswith("P"):
                parts.append({
                    "id": text.text,
                    "page": page_index,
                    "x_mm": round(text.x, 2),
                    "y_mm": round(text.y, 2),
                })
            elif text.text.startswith("G"):
                glue_locations.setdefault(text.text, []).append({
                    "page": page_index,
                    "x_mm": round(text.x, 2),
                    "y_mm": round(text.y, 2),
                })

    glue_edges = []
    issues = []
    for label in sorted(glue_locations):
        locations = glue_locations[label]
        status = "ok" if len(locations) == 2 else "check"
        if status != "ok":
            issues.append(f"{label} appears {len(locations)} times; expected 2")
        glue_edges.append({
            "id": label,
            "count": len(locations),
            "status": status,
            "locations": locations,
        })

    empty_pages = [
        index
        for index, page in enumerate(result.pages, 1)
        if not page.paths and not page.texts
    ]
    for page_index in empty_pages:
        issues.append(f"page {page_index} has no printable content")

    return {
        "pages": len(result.pages),
        "parts": parts,
        "glue_edges": glue_edges,
        "issues": issues,
        "legend": {
            "cut": "black solid line",
            "mountain": "red dash-dot line",
            "valley": "blue dashed line",
            "tab": "gray glue flap",
            "part_label": "Pxxx independent paper part",
            "glue_label": "Gxxx matching glue edge pair",
        },
    }


def export_assembly_guide(result: UnfoldResult, path: Path, job_id: str, report: dict, assembly_index: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assembly_index = assembly_index or build_assembly_index(result)
    page_links = "\n".join(
        f'<li><a href="layout_page_{idx}.svg" target="_blank">第 {idx} 页 SVG</a></li>'
        for idx in range(1, len(result.pages) + 1)
    )
    page_previews = "\n".join(
        f'''
        <figure>
          <figcaption>第 {idx} 页</figcaption>
          <img src="layout_page_{idx}.svg" alt="第 {idx} 页展开图">
        </figure>'''
        for idx in range(1, len(result.pages) + 1)
    )
    part_rows = "\n".join(
        f"<tr><td>{escape(part['id'])}</td><td>第 {part['page']} 页</td><td>{part['x_mm']} / {part['y_mm']} mm</td><td>先裁切、预折，再按 G 编号闭合。</td></tr>"
        for part in assembly_index["parts"]
    ) or '<tr><td colspan="4">没有检测到零件编号，请重新生成。</td></tr>'
    glue_rows = "\n".join(
        f"<tr><td>{escape(edge['id'])}</td><td>{edge['count']}</td><td>{escape(edge['status'])}</td><td>{escape(_format_locations(edge['locations']))}</td></tr>"
        for edge in assembly_index["glue_edges"]
    ) or '<tr><td colspan="4">没有需要粘合的胶边。若这是闭合 3D 模型，说明展开失败。</td></tr>'
    issue_items = "\n".join(f"<li>{escape(issue)}</li>" for issue in assembly_index["issues"]) or "<li>未发现空白页或胶边编号异常。</li>"
    unfold = report.get("unfold", {})
    score = escape(str(report.get("score", "--")))
    pass_text = "达到" if report.get("passes_70_target") else "未达到"
    pages = escape(str(unfold.get("pages", len(result.pages))))
    islands = escape(str(unfold.get("islands", "--")))
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>纸模拼装说明书 - {escape(job_id)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 28px; color: #172026; line-height: 1.55; }}
    h1 {{ font-size: 24px; margin: 0 0 12px; }}
    h2 {{ font-size: 17px; margin: 24px 0 8px; }}
    .meta, .legend, .steps, .warning, .preview-grid {{ border: 1px solid #d7dee2; border-radius: 8px; padding: 14px; }}
    .meta {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(132px, 1fr)); gap: 10px; background: #f7f9fa; }}
    .meta strong {{ display: block; max-width: 100%; overflow-wrap: anywhere; font-size: 20px; color: #0f766e; line-height: 1.15; }}
    .line {{ display: flex; align-items: center; gap: 10px; margin: 8px 0; }}
    .sample {{ width: 54px; height: 0; border-top: 2px solid #111; }}
    .mountain {{ border-top-color: #d14; border-top-style: dashed; }}
    .valley {{ border-top-color: #2166c2; border-top-style: dashed; }}
    .tab {{ width: 54px; height: 16px; border: 1px solid #777; background: #e8e8e8; }}
    a {{ color: #0b5f59; font-weight: 650; }}
    li {{ margin: 6px 0; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }}
    th, td {{ border: 1px solid #d7dee2; padding: 7px 8px; text-align: left; vertical-align: top; }}
    th {{ background: #f7f9fa; }}
    .warning {{ background: #fff8e8; border-color: #ead29b; }}
    .preview-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }}
    figure {{ margin: 0; }}
    figcaption {{ font-weight: 700; margin-bottom: 6px; }}
    img {{ width: 100%; border: 1px solid #d7dee2; background: #fff; }}
    @media (max-width: 680px) {{
      body {{ margin: 18px; }}
      .meta {{ grid-template-columns: 1fr 1fr; }}
      .meta strong {{ font-size: 17px; }}
      table {{ font-size: 12px; }}
    }}
    @media (max-width: 430px) {{
      .meta {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <h1>纸模拼装说明书</h1>
  <section class="meta">
    <div>Job ID<strong>{escape(job_id)}</strong></div>
    <div>质量分<strong>{score}</strong></div>
    <div>70% 目标<strong>{pass_text}</strong></div>
    <div>页数 / 展开片<strong>{pages} / {islands}</strong></div>
  </section>

  <h2>线型图例</h2>
  <section class="legend">
    <div class="line"><span class="sample"></span><span>黑色实线：裁切线，沿线剪开或激光切割。</span></div>
    <div class="line"><span class="sample mountain"></span><span>红色虚线：山折，折线向外凸。</span></div>
    <div class="line"><span class="sample valley"></span><span>蓝色虚线：谷折，折线向内凹。</span></div>
    <div class="line"><span class="tab"></span><span>灰色区域：粘贴边，涂胶后贴到相同编号的对应边。</span></div>
    <div class="line"><strong>P001</strong><span>零件编号：每个独立展开片一个编号，先裁切并预折单个零件。</span></div>
    <div class="line"><strong>G001</strong><span>胶边编号：相同编号应出现 2 次，一边带灰色 tab，另一边是被粘贴边。</span></div>
  </section>

  <h2>拼装规则</h2>
  <section class="steps">
    <ol>
      <li>打印 PDF 时使用 100% 比例，不要使用“适合页面”。</li>
      <li>沿黑色实线裁切外轮廓，保留灰色粘贴边。</li>
      <li>按红色/蓝色虚线预折所有折线。</li>
      <li>按 P001、P002 的顺序处理零件。先把单个零件内部折出形状，再粘合它和其它零件之间的 G 编号。</li>
      <li>找到相同的 G001、G002 这类胶边编号：带灰色 tab 的边涂胶，贴到另一个相同编号的边。</li>
      <li>优先闭合小零件和尖角区域，再把大面片拼接到主体。每次只涂一个 G 编号，避免错位。</li>
      <li>如果某个编号看不清，打开单页 SVG 放大查看。</li>
    </ol>
  </section>

  <h2>零件清单</h2>
  <table>
    <thead><tr><th>零件</th><th>所在页</th><th>位置</th><th>操作</th></tr></thead>
    <tbody>{part_rows}</tbody>
  </table>

  <h2>胶边索引</h2>
  <table>
    <thead><tr><th>编号</th><th>出现次数</th><th>状态</th><th>位置</th></tr></thead>
    <tbody>{glue_rows}</tbody>
  </table>

  <h2>异常检查</h2>
  <section class="warning">
    <ul>{issue_items}</ul>
  </section>

  <h2>每页预览</h2>
  <section class="preview-grid">
    {page_previews}
  </section>

  <h2>图纸文件</h2>
  <ul>
    <li><a href="layout.pdf" target="_blank">完整 PDF 打印文件</a></li>
    <li><a href="layout.svg" target="_blank">完整 SVG 总览</a></li>
    <li><a href="layout.dxf" target="_blank">DXF 切割文件</a></li>
    {page_links}
  </ul>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def _format_locations(locations: list[dict]) -> str:
    return "; ".join(f"第 {item['page']} 页 ({item['x_mm']}, {item['y_mm']} mm)" for item in locations)


def _svg_page_legend(offset: float, page: Page2D, page_index: int) -> list[str]:
    x = offset + 8.0
    y = 7.0
    return [
        f'<text class="page-label" x="{x:.3f}" y="{y:.3f}">Page {page_index}</text>',
        f'<line class="cut" x1="{x + 34:.3f}" y1="{y - 1:.3f}" x2="{x + 46:.3f}" y2="{y - 1:.3f}"/>',
        f'<text class="legend-text" x="{x + 49:.3f}" y="{y:.3f}">cut</text>',
        f'<line class="mountain" x1="{x + 66:.3f}" y1="{y - 1:.3f}" x2="{x + 80:.3f}" y2="{y - 1:.3f}"/>',
        f'<text class="legend-text" x="{x + 83:.3f}" y="{y:.3f}">mountain</text>',
        f'<line class="valley" x1="{x + 116:.3f}" y1="{y - 1:.3f}" x2="{x + 130:.3f}" y2="{y - 1:.3f}"/>',
        f'<text class="legend-text" x="{x + 133:.3f}" y="{y:.3f}">valley</text>',
        f'<rect class="tab" x="{page.width + offset - 38:.3f}" y="{y - 5:.3f}" width="12" height="6"/>',
        f'<text class="legend-text" x="{page.width + offset - 23:.3f}" y="{y:.3f}">tab</text>',
    ]


def _pdf_page_legend(page: Page2D, page_index: int) -> list[str]:
    y = page.height - 8.0
    return [
        "0 0 0 rg",
        f"BT /F1 5 Tf 8.000 {y:.3f} Td (Page {page_index}) Tj ET",
        "0 0 0 RG [] 0 d 0.35 w",
        f"42.000 {y + 1:.3f} m 54.000 {y + 1:.3f} l S",
        f"BT /F1 3.5 Tf 57.000 {y:.3f} Td (cut) Tj ET",
        "0.82 0.17 0.25 RG [4 2 1 2] 0 d 0.3 w",
        f"74.000 {y + 1:.3f} m 88.000 {y + 1:.3f} l S",
        "0 0 0 rg",
        f"BT /F1 3.5 Tf 91.000 {y:.3f} Td (mountain) Tj ET",
        "0.13 0.40 0.76 RG [2 2] 0 d 0.3 w",
        f"124.000 {y + 1:.3f} m 138.000 {y + 1:.3f} l S",
        "0 0 0 rg",
        f"BT /F1 3.5 Tf 141.000 {y:.3f} Td (valley) Tj ET",
        "[] 0 d",
    ]


def _pdf_stroke_color(kind: str) -> str:
    return {
        "mountain": "0.82 0.17 0.25 RG",
        "valley": "0.13 0.40 0.76 RG",
        "tab": "0.49 0.54 0.57 RG",
        "tab-arrow": "0.06 0.46 0.43 RG",
    }.get(kind, "0 0 0 RG")


def _svg_path(item: Path2D) -> str:
    cls = escape(item.kind)
    if item.kind == "tab":
        points = " ".join(f"{x:.3f},{y:.3f}" for x, y in item.points)
        return f'<polygon class="{cls}" points="{points}"/>'
    if item.kind == "tab-arrow" and len(item.points) == 2:
        a, b = item.points
        return f'<line class="{cls}" x1="{a[0]:.3f}" y1="{a[1]:.3f}" x2="{b[0]:.3f}" y2="{b[1]:.3f}"/>'
    if len(item.points) == 2:
        a, b = item.points
        return f'<line class="{cls}" x1="{a[0]:.3f}" y1="{a[1]:.3f}" x2="{b[0]:.3f}" y2="{b[1]:.3f}"/>'
    points = " ".join(f"{x:.3f},{y:.3f}" for x, y in item.points)
    return f'<polyline class="{cls}" points="{points}"/>'


def _svg_text(item: Text2D) -> str:
    return f'<text class="{escape(item.kind)}" x="{item.x:.3f}" y="{item.y:.3f}">{escape(item.text)}</text>'


def _offset_path(item: Path2D, dx: float, dy: float) -> Path2D:
    return Path2D(item.kind, [(x + dx, y + dy) for x, y in item.points], item.label)


def _pdf_escape_text(text: str) -> str:
    return text.encode("ascii", "ignore").decode("ascii").replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _write_pdf(path: Path, objects: list[bytes]) -> None:
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode("ascii"))
        output.extend(obj)
        output.extend(b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(bytes(output))
