from __future__ import annotations

import math
from dataclasses import dataclass, field

from .mesh import Face, Mesh, Vec2, distance, edge_key, face_edges, v_cross, v_dot, v_norm, v_sub


@dataclass
class Path2D:
    kind: str
    points: list[Vec2]
    label: str = ""


@dataclass
class Text2D:
    text: str
    x: float
    y: float
    kind: str = "label"


@dataclass
class Page2D:
    width: float
    height: float
    paths: list[Path2D] = field(default_factory=list)
    texts: list[Text2D] = field(default_factory=list)


@dataclass
class UnfoldResult:
    pages: list[Page2D]
    stats: dict


@dataclass
class RawIsland:
    face_ids: set[int]
    face_points: dict[int, list[Vec2]]
    fold_edges: set[tuple[int, int]]
    overlaps: int


PAPER_SIZES = {
    "A4": (210.0, 297.0),
    "A3": (297.0, 420.0),
    "600x400": (600.0, 400.0),
    "900x600": (900.0, 600.0),
}


def unfold_mesh(
    mesh: Mesh,
    paper: str = "A4",
    tab_width: float = 6.0,
    target_size_mm: float = 160.0,
    max_faces_per_island: int = 80,
) -> UnfoldResult:
    if not mesh.faces:
        raise ValueError("mesh has no faces")
    page_width, page_height = PAPER_SIZES.get(paper, PAPER_SIZES["A4"])
    scale = _paper_safe_scale(mesh, target_size_mm, page_width, page_height)
    islands = _build_overlap_free_islands(
        mesh,
        scale,
        max_faces_per_island=max_faces_per_island,
        max_island_width=page_width - 32.0,
        max_island_height=page_height - 32.0,
    )
    pages = _layout_islands(mesh, islands, page_width, page_height, scale, tab_width)
    return UnfoldResult(
        pages=pages,
        stats={
            "faces": len(mesh.faces),
            "vertices": len(mesh.vertices),
            "islands": len(islands),
            "parts": len(islands),
            "pages": len(pages),
            "scale_mm_per_unit": scale,
            "paper": paper,
            "tab_width_mm": tab_width,
            "algorithm": "edge-unfolding-greedy-overlap-free-v1",
            "paper_basis": [
                "dual graph unfold-tree edge unfolding",
                "overlap-free multi-patch segmentation",
                "glue tab generation on cut edges",
            ],
        },
    )


def _paper_safe_scale(mesh: Mesh, target_size_mm: float, page_width: float, page_height: float) -> float:
    base_scale = target_size_mm / max(mesh.max_extent(), 1e-9)
    longest_edge = max((mesh.edge_length(edge) for edge in mesh.edge_faces()), default=mesh.max_extent())
    printable_edge = min(page_width, page_height) - 36.0
    edge_scale = printable_edge / max(longest_edge, 1e-9)
    return min(base_scale, edge_scale)


def _build_overlap_free_islands(
    mesh: Mesh,
    scale: float,
    max_faces_per_island: int,
    max_island_width: float,
    max_island_height: float,
) -> list[RawIsland]:
    face_to_island = {face_id: face_id for face_id in range(len(mesh.faces))}
    island_faces: dict[int, set[int]] = {face_id: {face_id} for face_id in range(len(mesh.faces))}
    adjacency = _dual_adjacency(mesh)
    edges = []
    for a, neighbors in adjacency.items():
        for b, edge in neighbors:
            if a < b:
                edges.append((mesh.edge_length(edge), a, b))
    edges.sort(reverse=True)

    changed = True
    while changed:
        changed = False
        for _, a, b in edges:
            ia = face_to_island[a]
            ib = face_to_island[b]
            if ia == ib:
                continue
            merged = island_faces[ia] | island_faces[ib]
            if len(merged) > max_faces_per_island:
                continue
            candidate = _unfold_face_set(mesh, merged, scale)
            if candidate.overlaps == 0 and _island_fits_page(candidate, max_island_width, max_island_height):
                keep, drop = (ia, ib) if ia < ib else (ib, ia)
                island_faces[keep] = merged
                del island_faces[drop]
                for face_id in merged:
                    face_to_island[face_id] = keep
                changed = True

    islands = [_unfold_face_set(mesh, faces, scale) for faces in island_faces.values()]
    return sorted(islands, key=lambda item: (min(item.face_ids), len(item.face_ids)))


def _island_fits_page(island: RawIsland, max_width: float, max_height: float) -> bool:
    min_x, min_y, max_x, max_y = _face_points_bounds(island.face_points)
    width = max_x - min_x
    height = max_y - min_y
    return width <= max_width and height <= max_height


def _dual_adjacency(mesh: Mesh) -> dict[int, list[tuple[int, tuple[int, int]]]]:
    adjacency: dict[int, list[tuple[int, tuple[int, int]]]] = {i: [] for i in range(len(mesh.faces))}
    for edge, faces in mesh.edge_faces().items():
        if len(faces) == 2:
            a, b = faces
            adjacency[a].append((b, edge))
            adjacency[b].append((a, edge))
    return adjacency


def _unfold_face_set(mesh: Mesh, face_ids: set[int], scale: float) -> RawIsland:
    adjacency = _dual_adjacency(mesh)
    root = min(face_ids)
    parent: dict[int, tuple[int, tuple[int, int]]] = {}
    order = [root]
    queue = [root]
    seen = {root}
    while queue:
        current = queue.pop(0)
        for neighbor, edge in adjacency[current]:
            if neighbor not in face_ids or neighbor in seen:
                continue
            seen.add(neighbor)
            parent[neighbor] = (current, edge)
            order.append(neighbor)
            queue.append(neighbor)
    if seen != face_ids:
        missing = face_ids - seen
        raise ValueError(f"face set is not connected: missing {sorted(missing)[:5]}")

    face_points: dict[int, list[Vec2]] = {root: _root_triangle_points(mesh, root, scale)}
    fold_edges: set[tuple[int, int]] = set()
    for face_id in order[1:]:
        parent_id, shared = parent[face_id]
        face_points[face_id] = _place_child_face(mesh, parent_id, face_id, shared, face_points[parent_id], scale)
        fold_edges.add(edge_key(*shared))
    overlaps = _count_overlaps(mesh, face_points)
    return RawIsland(face_ids=set(face_ids), face_points=face_points, fold_edges=fold_edges, overlaps=overlaps)


def _root_triangle_points(mesh: Mesh, face_id: int, scale: float) -> list[Vec2]:
    face = mesh.faces[face_id]
    a, b, c = [mesh.vertices[i] for i in face]
    ab = distance(a, b) * scale
    ac = distance(a, c) * scale
    bc = distance(b, c) * scale
    x = (ac * ac + ab * ab - bc * bc) / max(2 * ab, 1e-9)
    y = math.sqrt(max(ac * ac - x * x, 0.0))
    return [(0.0, 0.0), (ab, 0.0), (x, y)]


def _place_child_face(
    mesh: Mesh,
    parent_id: int,
    child_id: int,
    shared_edge: tuple[int, int],
    parent_points: list[Vec2],
    scale: float,
) -> list[Vec2]:
    parent_face = mesh.faces[parent_id]
    child_face = mesh.faces[child_id]
    a_vid, b_vid = shared_edge
    parent_lookup = {vid: parent_points[i] for i, vid in enumerate(parent_face)}
    a2 = parent_lookup[a_vid]
    b2 = parent_lookup[b_vid]
    child_third = next(vid for vid in child_face if vid not in shared_edge)
    parent_third = next(vid for vid in parent_face if vid not in shared_edge)
    p2 = parent_lookup[parent_third]

    ac = distance(mesh.vertices[a_vid], mesh.vertices[child_third]) * scale
    bc = distance(mesh.vertices[b_vid], mesh.vertices[child_third]) * scale
    c1, c2 = _circle_intersections(a2, b2, ac, bc)
    parent_side = _side(a2, b2, p2)
    chosen = c1 if _side(a2, b2, c1) * parent_side < 0 else c2
    if abs(parent_side) < 1e-9:
        chosen = c1
    lookup = {a_vid: a2, b_vid: b2, child_third: chosen}
    return [lookup[vid] for vid in child_face]


def _circle_intersections(a: Vec2, b: Vec2, ra: float, rb: float) -> tuple[Vec2, Vec2]:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    d = math.hypot(dx, dy)
    if d <= 1e-9:
        return a, a
    x = (ra * ra - rb * rb + d * d) / (2 * d)
    h = math.sqrt(max(ra * ra - x * x, 0.0))
    ux, uy = dx / d, dy / d
    px, py = a[0] + x * ux, a[1] + x * uy
    perp = (-uy, ux)
    return (px + h * perp[0], py + h * perp[1]), (px - h * perp[0], py - h * perp[1])


def _count_overlaps(mesh: Mesh, face_points: dict[int, list[Vec2]]) -> int:
    items = list(face_points.items())
    overlaps = 0
    for i in range(len(items)):
        face_a, points_a = items[i]
        for j in range(i + 1, len(items)):
            face_b, points_b = items[j]
            if _positive_intersection_area(points_a, points_b) > 1e-5:
                overlaps += 1
    return overlaps


def _positive_intersection_area(subject: list[Vec2], clip: list[Vec2]) -> float:
    subject = _ensure_ccw(subject)
    clip = _ensure_ccw(clip)
    output = subject[:]
    for i in range(len(clip)):
        a = clip[i]
        b = clip[(i + 1) % len(clip)]
        if not output:
            return 0.0
        current = output
        output = []
        prev = current[-1]
        for point in current:
            if _inside(a, b, point):
                if not _inside(a, b, prev):
                    output.append(_line_intersection(prev, point, a, b))
                output.append(point)
            elif _inside(a, b, prev):
                output.append(_line_intersection(prev, point, a, b))
            prev = point
    return abs(_poly_area(output))


def _layout_islands(
    mesh: Mesh,
    islands: list[RawIsland],
    page_width: float,
    page_height: float,
    scale: float,
    tab_width: float,
) -> list[Page2D]:
    margin = 12.0
    header_height = 14.0
    gap = 8.0
    pages = [Page2D(page_width, page_height)]
    x = margin
    y = margin + header_height
    row_height = 0.0
    label_map = _edge_label_map(mesh)

    drawable = []
    for island in islands:
        paths, texts = _island_drawables(mesh, island, scale, tab_width, label_map)
        min_x, min_y, max_x, max_y = _draw_bounds(paths, texts)
        width = max_x - min_x
        height = max_y - min_y
        drawable.append((island, paths, texts, min_x, min_y, width, height))
    drawable.sort(key=lambda item: item[5] * item[6], reverse=True)

    for part_index, (_, paths, texts, min_x, min_y, width, height) in enumerate(drawable, 1):
        current = pages[-1]
        if _page_has_content(current) and x + width > page_width - margin:
            x = margin
            y += row_height + gap
            row_height = 0.0
        if _page_has_content(current) and y + height > page_height - margin:
            pages.append(Page2D(page_width, page_height))
            x = margin
            y = margin + header_height
            row_height = 0.0
        dx = x - min_x
        dy = y - min_y
        page = pages[-1]
        page.paths.extend(_translate_paths(paths, dx, dy))
        page.texts.append(Text2D(f"P{part_index:03d}", x + 4.0, y + 4.0, "part-label"))
        page.texts.extend([Text2D(t.text, t.x + dx, t.y + dy, t.kind) for t in texts])
        x += width + gap
        row_height = max(row_height, height)
    return pages


def _island_drawables(
    mesh: Mesh,
    island: RawIsland,
    scale: float,
    tab_width: float,
    label_map: dict[tuple[int, int], str],
) -> tuple[list[Path2D], list[Text2D]]:
    paths: list[Path2D] = []
    texts: list[Text2D] = []
    edge_faces = mesh.edge_faces()
    island_faces = island.face_ids
    drawn_fold_edges: set[tuple[int, int]] = set()

    for face_id, points in island.face_points.items():
        face = mesh.faces[face_id]
        lookup = {vid: points[i] for i, vid in enumerate(face)}
        for raw_edge in face_edges(face):
            key = edge_key(*raw_edge)
            p = lookup[raw_edge[0]]
            q = lookup[raw_edge[1]]
            adjacent = [fid for fid in edge_faces.get(key, []) if fid != face_id]
            adjacent_in_island = adjacent and adjacent[0] in island_faces
            if adjacent_in_island and key in island.fold_edges:
                if key in drawn_fold_edges:
                    continue
                drawn_fold_edges.add(key)
                fold = _fold_type(mesh, face_id, adjacent[0], key)
                paths.append(Path2D(fold, [p, q]))
                continue
            label = label_map.get(key, "")
            paths.append(Path2D("cut", [p, q], label))
            owns_tab = label and _tab_owner(face_id, adjacent[0] if adjacent else None)
            if owns_tab:
                tab = _tab_polygon(points, face, raw_edge, tab_width)
                if tab:
                    paths.append(Path2D("tab", tab, label))
                    mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
                    cx = sum(point[0] for point in tab) / len(tab)
                    cy = sum(point[1] for point in tab) / len(tab)
                    paths.append(Path2D("tab-arrow", [(mx, my), (cx, cy)], label))
                    texts.append(Text2D(label, cx, cy, "edge-label"))
            elif label:
                mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
                texts.append(Text2D(label, mx, my, "edge-label"))
    return paths, texts


def _edge_label_map(mesh: Mesh) -> dict[tuple[int, int], str]:
    labels = {}
    index = 1
    for edge, faces in sorted(mesh.edge_faces().items()):
        if len(faces) == 2:
            labels[edge] = f"G{index:03d}"
            index += 1
    return labels


def _tab_owner(face_id: int, adjacent_face: int | None) -> bool:
    return adjacent_face is not None and face_id < adjacent_face


def _tab_polygon(points: list[Vec2], face: Face, raw_edge: tuple[int, int], width: float) -> list[Vec2] | None:
    lookup = {vid: points[i] for i, vid in enumerate(face)}
    p = lookup[raw_edge[0]]
    q = lookup[raw_edge[1]]
    r = lookup[next(vid for vid in face if vid not in raw_edge)]
    ex, ey = q[0] - p[0], q[1] - p[1]
    length = math.hypot(ex, ey)
    if length <= 1e-9:
        return None
    nx, ny = -ey / length, ex / length
    mid = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
    if (r[0] - mid[0]) * nx + (r[1] - mid[1]) * ny > 0:
        nx, ny = -nx, -ny
    inset = min(length * 0.18, width * 0.6)
    p2 = (p[0] + ex / length * inset, p[1] + ey / length * inset)
    q2 = (q[0] - ex / length * inset, q[1] - ey / length * inset)
    return [p, q, (q2[0] + nx * width, q2[1] + ny * width), (p2[0] + nx * width, p2[1] + ny * width)]


def _fold_type(mesh: Mesh, a: int, b: int, edge: tuple[int, int]) -> str:
    n1 = mesh.face_normal(a)
    n2 = mesh.face_normal(b)
    va, vb = mesh.vertices[edge[0]], mesh.vertices[edge[1]]
    e = v_norm(v_sub(vb, va))
    sign = v_dot(v_cross(n1, n2), e)
    return "valley" if sign >= 0 else "mountain"


def _draw_bounds(paths: list[Path2D], texts: list[Text2D]) -> tuple[float, float, float, float]:
    xs = [p[0] for path in paths for p in path.points] + [text.x for text in texts]
    ys = [p[1] for path in paths for p in path.points] + [text.y for text in texts]
    return min(xs), min(ys), max(xs), max(ys)


def _face_points_bounds(face_points: dict[int, list[Vec2]]) -> tuple[float, float, float, float]:
    xs = [point[0] for points in face_points.values() for point in points]
    ys = [point[1] for points in face_points.values() for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _page_has_content(page: Page2D) -> bool:
    return bool(page.paths or page.texts)


def _translate_paths(paths: list[Path2D], dx: float, dy: float) -> list[Path2D]:
    return [Path2D(path.kind, [(x + dx, y + dy) for x, y in path.points], path.label) for path in paths]


def _ensure_ccw(poly: list[Vec2]) -> list[Vec2]:
    return poly if _poly_area(poly) >= 0 else list(reversed(poly))


def _poly_area(poly: list[Vec2]) -> float:
    if len(poly) < 3:
        return 0.0
    total = 0.0
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        total += p[0] * q[1] - q[0] * p[1]
    return total / 2.0


def _inside(a: Vec2, b: Vec2, p: Vec2) -> bool:
    return _side(a, b, p) >= -1e-9


def _side(a: Vec2, b: Vec2, p: Vec2) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _line_intersection(p1: Vec2, p2: Vec2, q1: Vec2, q2: Vec2) -> Vec2:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) <= 1e-12:
        return p2
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    return px, py
