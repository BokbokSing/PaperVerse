from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def evaluate_p3sam_segmentation_quality(
    input_mesh: Path | str,
    candidates: Iterable[Path | str],
    *,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    import trimesh
    from sklearn.metrics import adjusted_rand_score

    input_mesh = Path(input_mesh)
    mesh = trimesh.load(input_mesh, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("P3-SAM quality input must load as one triangular mesh")
    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
    source_component_sizes = _face_component_sizes(len(mesh.faces), adjacency)
    source_component_count = int(len(source_component_sizes))
    tiny_threshold = max(20, int(len(mesh.faces) * 0.0001))
    source_tiny_ratio = float(
        source_component_sizes[source_component_sizes < tiny_threshold].sum() / max(len(mesh.faces), 1)
    )
    candidate_reports = []
    arrays = []
    for value in candidates:
        path = Path(value)
        face_ids = np.load(path)
        if face_ids.shape != (len(mesh.faces),):
            raise ValueError(f"face-id count mismatch for {path}: {face_ids.shape} != {(len(mesh.faces),)}")
        arrays.append((path, face_ids.astype(np.int64, copy=False)))
        candidate_reports.append(_evaluate_one(
            mesh,
            face_ids,
            path,
            adjacency=adjacency,
            source_component_count=source_component_count,
            source_tiny_component_face_ratio=source_tiny_ratio,
        ))

    repeatability = []
    for left_index in range(len(arrays)):
        for right_index in range(left_index + 1, len(arrays)):
            left_path, left = arrays[left_index]
            right_path, right = arrays[right_index]
            score = float(adjusted_rand_score(left, right))
            repeatability.append({
                "left": str(left_path.resolve()),
                "right": str(right_path.resolve()),
                "adjusted_rand_index": round(score, 6),
            })
    mean_ari = float(np.mean([item["adjusted_rand_index"] for item in repeatability])) if repeatability else None
    best = max(candidate_reports, key=lambda item: item["geometric_quality_score"], default=None)
    fragmented_source = source_component_count > 32
    geometry_passed = bool(
        best
        and best["face_coverage"] >= 0.98
        and (
            best["topology_preservation_score"] >= 0.80
            if fragmented_source
            else best["weighted_label_connectivity"] >= 0.90
        )
        and best["tiny_component_face_ratio_excess_over_source"] <= 0.03
        and 2 <= best["part_count"] <= 128
        and (mean_ari is None or mean_ari >= 0.75)
    )
    hard_failures = []
    if not geometry_passed:
        hard_failures.append("p3sam_geometric_quality")
    if mean_ari is None:
        hard_failures.append("p3sam_repeatability_not_measured")
    elif mean_ari < 0.75:
        hard_failures.append("p3sam_cross_seed_instability")
    hard_failures.append("semantic_required_part_recall_not_measured")
    report = {
        "schema_version": "v1.10",
        "stage": "p3sam_mac_segmentation_quality",
        "status": "passed_geometry_failed_production_gate" if geometry_passed else "failed",
        "source_mesh": str(input_mesh.resolve()),
        "mesh": {
            "face_count": int(len(mesh.faces)),
            "connected_component_count": source_component_count,
            "tiny_component_face_ratio": round(source_tiny_ratio, 6),
            "fragmented_source": fragmented_source,
        },
        "candidates": candidate_reports,
        "repeatability": {
            "pair_count": len(repeatability),
            "mean_adjusted_rand_index": round(mean_ari, 6) if mean_ari is not None else None,
            "pairs": repeatability,
        },
        "selected_candidate": best["face_ids"] if best else None,
        "claims": {
            "can_claim_p3sam_mps_geometric_quality": geometry_passed,
            "can_claim_p3sam_mps_repeatability": mean_ari is not None and mean_ari >= 0.75,
            "can_claim_semantic_required_part_recall": False,
            "can_integrate_production_pipeline": False,
        },
        "hard_failures": hard_failures,
        "claim_boundary": (
            "Geometry-only P3-SAM quality cannot authorize production routing until source-view semantic required-part "
            "recall and AbstractMesh downstream compatibility are measured."
        ),
    }
    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def evaluate_p3sam_refined_semantic_repeatability(
    candidates: Iterable[Path | str],
    *,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    from sklearn.metrics import adjusted_rand_score

    loaded = []
    all_roles: set[str] = set()
    for value in candidates:
        path = Path(value)
        payload = json.loads(path.read_text(encoding="utf-8"))
        face_count = int(payload.get("face_count", 0))
        labels = np.full(face_count, "unassigned", dtype=object)
        for part in payload.get("parts", []):
            face_ids = np.asarray(part.get("face_ids", []), dtype=np.int64)
            if np.any((face_ids < 0) | (face_ids >= face_count)):
                raise ValueError(f"invalid refined face ids in {path}")
            role = str(part.get("semantic_role", part.get("semantic_label", "unknown")))
            labels[face_ids] = role
            all_roles.add(role)
        loaded.append((path, payload, labels))
    if len({len(item[2]) for item in loaded}) > 1:
        raise ValueError("refined semantic candidates do not share one face count")
    role_to_id = {role: index for index, role in enumerate(sorted(all_roles | {"unassigned"}))}
    pairs = []
    for left_index in range(len(loaded)):
        for right_index in range(left_index + 1, len(loaded)):
            left_path, _, left_labels = loaded[left_index]
            right_path, _, right_labels = loaded[right_index]
            left_numeric = np.asarray([role_to_id[str(value)] for value in left_labels], dtype=np.int32)
            right_numeric = np.asarray([role_to_id[str(value)] for value in right_labels], dtype=np.int32)
            role_iou = {}
            for role in sorted(all_roles):
                left_mask = left_labels == role
                right_mask = right_labels == role
                union = int(np.count_nonzero(left_mask | right_mask))
                role_iou[role] = round(
                    float(np.count_nonzero(left_mask & right_mask) / max(union, 1)),
                    6,
                )
            pairs.append({
                "left": str(left_path.resolve()),
                "right": str(right_path.resolve()),
                "adjusted_rand_index": round(float(adjusted_rand_score(left_numeric, right_numeric)), 6),
                "exact_semantic_face_agreement": round(float(np.mean(left_numeric == right_numeric)), 6),
                "per_role_iou": role_iou,
            })
    mean_ari = float(np.mean([item["adjusted_rand_index"] for item in pairs])) if pairs else 0.0
    minimum_role_iou = min(
        (value for item in pairs for value in item["per_role_iou"].values()),
        default=0.0,
    )
    all_complete = bool(loaded) and all(
        bool(payload.get("quality", {}).get("can_claim_complete_required_part_graph", False))
        for _, payload, _ in loaded
    )
    repeatability_passed = bool(pairs and mean_ari >= 0.80 and minimum_role_iou >= 0.65)
    hard_failures = []
    if not repeatability_passed:
        hard_failures.append("p3sam_refined_semantic_repeatability")
    if not all_complete:
        hard_failures.append("required_part_graph_incomplete")
    report = {
        "schema_version": "v1.10",
        "stage": "p3sam_refined_semantic_repeatability",
        "status": "passed_repeatability_failed_production_gate" if repeatability_passed else "failed",
        "candidate_count": len(loaded),
        "pairs": pairs,
        "metrics": {
            "mean_adjusted_rand_index": round(mean_ari, 6),
            "minimum_per_role_iou": round(float(minimum_role_iou), 6),
        },
        "claims": {
            "can_claim_refined_semantic_repeatability": repeatability_passed,
            "can_claim_complete_required_part_graph": all_complete,
            "can_integrate_production_pipeline": False,
        },
        "hard_failures": hard_failures,
        "claim_boundary": (
            "Repeatability proves stable face assignment only. Production routing remains disabled until each candidate "
            "also passes required-part, AbstractMesh, unfold, and texture gates."
        ),
    }
    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _evaluate_one(
    mesh: Any,
    face_ids: np.ndarray,
    path: Path,
    *,
    adjacency: np.ndarray | None = None,
    source_component_count: int = 1,
    source_tiny_component_face_ratio: float = 0.0,
) -> dict[str, Any]:
    valid = face_ids >= 0
    labels = sorted(int(value) for value in np.unique(face_ids[valid]))
    adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64) if adjacency is None else adjacency
    parent = np.arange(len(face_ids), dtype=np.int64)

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = int(parent[value])
        return value

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    same_label = face_ids[adjacency[:, 0]] == face_ids[adjacency[:, 1]]
    for left, right in adjacency[same_label]:
        if face_ids[left] >= 0:
            union(int(left), int(right))

    components: dict[tuple[int, int], int] = {}
    for face_index in np.flatnonzero(valid):
        key = (int(face_ids[face_index]), find(int(face_index)))
        components[key] = components.get(key, 0) + 1
    by_label: dict[int, list[int]] = {label: [] for label in labels}
    for (label, _), count in components.items():
        by_label[label].append(count)
    largest_sum = sum(max(counts) for counts in by_label.values() if counts)
    tiny_threshold = max(20, int(len(face_ids) * 0.0001))
    tiny_faces = sum(count for count in components.values() if count < tiny_threshold)
    crossing = int(np.count_nonzero(face_ids[adjacency[:, 0]] != face_ids[adjacency[:, 1]]))
    label_sizes = [int(np.count_nonzero(face_ids == label)) for label in labels]
    dominant = max(label_sizes, default=0) / max(int(np.count_nonzero(valid)), 1)
    connectivity = largest_sum / max(int(np.count_nonzero(valid)), 1)
    tiny_ratio = tiny_faces / max(int(np.count_nonzero(valid)), 1)
    component_amplification = len(components) / max(source_component_count, 1)
    excess_component_ratio = max(0.0, component_amplification - 1.0)
    topology_preservation = 1.0 - min(excess_component_ratio / 0.10, 1.0)
    tiny_excess = max(0.0, tiny_ratio - source_tiny_component_face_ratio)
    boundary_ratio = crossing / max(len(adjacency), 1)
    score = (
        0.25 * float(np.mean(valid))
        + 0.35 * topology_preservation
        + 0.20 * (1.0 - min(tiny_excess / 0.05, 1.0))
        + 0.10 * (1.0 - min(boundary_ratio / 0.35, 1.0))
        + 0.10 * (1.0 - max(dominant - 0.95, 0.0) / 0.05)
    )
    return {
        "face_ids": str(path.resolve()),
        "part_count": len(labels),
        "face_coverage": round(float(np.mean(valid)), 6),
        "component_count": len(components),
        "weighted_label_connectivity": round(connectivity, 6),
        "source_component_count": int(source_component_count),
        "component_amplification_ratio": round(component_amplification, 6),
        "topology_preservation_score": round(topology_preservation, 6),
        "tiny_component_face_ratio": round(tiny_ratio, 6),
        "source_tiny_component_face_ratio": round(source_tiny_component_face_ratio, 6),
        "tiny_component_face_ratio_excess_over_source": round(tiny_excess, 6),
        "boundary_edge_ratio": round(boundary_ratio, 6),
        "dominant_label_ratio": round(dominant, 6),
        "label_face_counts": label_sizes,
        "geometric_quality_score": round(float(np.clip(score, 0.0, 1.0)), 6),
    }


def _connected_face_component_count(face_count: int, adjacency: np.ndarray) -> int:
    """Count topology components without materializing copied submeshes."""
    return int(len(_face_component_sizes(face_count, adjacency)))


def _face_component_sizes(face_count: int, adjacency: np.ndarray) -> np.ndarray:
    if face_count <= 0:
        return np.empty(0, dtype=np.int64)
    parent = np.arange(face_count, dtype=np.int64)

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = int(parent[value])
        return value

    for left, right in adjacency:
        left_root = find(int(left))
        right_root = find(int(right))
        if left_root != right_root:
            parent[right_root] = left_root
    roots = np.empty(face_count, dtype=np.int64)
    for value in range(face_count):
        roots[value] = find(value)
    _, counts = np.unique(roots, return_counts=True)
    return counts.astype(np.int64, copy=False)
