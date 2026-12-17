from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .hunyuan_cpu_custom_rasterizer import build_cpu_custom_rasterizer_module


ROOT = Path(__file__).resolve().parents[2]
MAXINT = 2147483647
DEPTH_QUANTIZATION = 2 << 17
OFFICIAL_SOURCES = (
    ROOT / "vendor/Hunyuan3D-2/hy3dgen/texgen/custom_rasterizer/lib/custom_rasterizer_kernel/rasterizer.h",
    ROOT / "vendor/Hunyuan3D-2/hy3dgen/texgen/custom_rasterizer/lib/custom_rasterizer_kernel/rasterizer.cpp",
    ROOT / "vendor/Hunyuan3D-2/hy3dgen/texgen/custom_rasterizer/lib/custom_rasterizer_kernel/rasterizer_gpu.cu",
)


def rasterize_official_source_oracle(
    positions: np.ndarray,
    faces: np.ndarray,
    resolution: tuple[int, int],
    *,
    depth_prior: np.ndarray | None = None,
    occlusion_truncation: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Independent NumPy translation of Hunyuan custom_rasterizer semantics."""
    positions = np.asarray(positions, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    height, width = int(resolution[0]), int(resolution[1])
    if positions.ndim != 2 or positions.shape[1] != 4:
        raise ValueError("positions must have shape [vertex_count, 4]")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape [face_count, 3]")
    if np.any(np.abs(positions[:, 3]) <= 1e-12):
        raise ValueError("clip-space w must be non-zero")
    if depth_prior is not None:
        depth_prior = np.asarray(depth_prior, dtype=np.float64)
        if depth_prior.shape != (height, width):
            raise ValueError("depth_prior must match resolution")

    screen = _screen_vertices(positions, width=width, height=height).astype(np.float32)
    background_token = MAXINT * MAXINT + (MAXINT - 1)
    zbuffer = np.full((height, width), background_token, dtype=np.int64)
    for face_index, face in enumerate(faces):
        triangle = screen[face]
        x_min = float(np.min(triangle[:, 0]))
        x_max = float(np.max(triangle[:, 0]))
        y_min = float(np.min(triangle[:, 1]))
        y_max = float(np.max(triangle[:, 1]))
        px = int(x_min)
        while px < x_max + 1.0:
            if 0 <= px < width:
                py = int(y_min)
                while py < y_max + 1.0:
                    if 0 <= py < height:
                        barycentric = _barycentric_2d_float32(triangle[:, :2], np.asarray([px + 0.5, py + 0.5], dtype=np.float32))
                        if np.all((barycentric >= 0.0) & (barycentric <= 1.0)):
                            depth = float(np.float32(
                                np.float32(barycentric[0] * triangle[0, 2])
                                + np.float32(barycentric[1] * triangle[1, 2])
                                + np.float32(barycentric[2] * triangle[2, 2])
                            ))
                            if depth_prior is not None:
                                threshold = float(depth_prior[py, px]) * 0.49999 + 0.5 + occlusion_truncation
                                if depth < threshold:
                                    py += 1
                                    continue
                            z_quantized = int(depth * DEPTH_QUANTIZATION)
                            token = z_quantized * MAXINT + (face_index + 1)
                            if token < int(zbuffer[py, px]):
                                zbuffer[py, px] = token
                    py += 1
            px += 1

    face_indices = np.zeros((height, width), dtype=np.int32)
    barycentric_map = np.zeros((height, width, 3), dtype=np.float64)
    for py, px in np.argwhere(zbuffer != background_token):
        encoded_face = int(zbuffer[py, px]) % MAXINT
        if encoded_face == MAXINT - 1:
            continue
        face_indices[py, px] = encoded_face
        face = faces[encoded_face - 1]
        affine = _barycentric_2d_float32(
            screen[face, :2],
            np.asarray([px + 0.5, py + 0.5], dtype=np.float32),
        )
        perspective = np.asarray(affine / positions[face, 3], dtype=np.float32)
        perspective *= np.float32(1.0 / max(float(np.sum(perspective, dtype=np.float32)), 1e-20))
        barycentric_map[py, px] = perspective
    return {
        "face_indices": face_indices,
        "barycentric": barycentric_map,
        "zbuffer": zbuffer,
    }


def interpolate_vertex_attributes(
    attributes: np.ndarray,
    faces: np.ndarray,
    face_indices: np.ndarray,
    barycentric: np.ndarray,
) -> np.ndarray:
    attributes = np.asarray(attributes, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    face_indices = np.asarray(face_indices, dtype=np.int64)
    barycentric = np.asarray(barycentric, dtype=np.float64)
    output = np.zeros((*face_indices.shape, attributes.shape[1]), dtype=np.float64)
    covered = face_indices > 0
    selected = faces[face_indices[covered] - 1]
    output[covered] = np.sum(attributes[selected] * barycentric[covered, :, None], axis=1)
    return output


def run_rasterizer_conformance(
    output_dir: Path | str,
    *,
    resolution: int = 64,
    build_root: Path | str | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    build_root = Path(build_root) if build_root else ROOT / "artifacts/hunyuan3d_paint/cpu_custom_rasterizer"
    source_signature = _official_source_signature()
    try:
        backend, build_report = build_cpu_custom_rasterizer_module(build_root=build_root)
        backend_status = "cpp_extension"
        backend_error = ""
    except Exception as exc:
        backend = None
        build_report = {}
        backend_status = "unavailable"
        backend_error = f"{type(exc).__name__}: {exc}"

    fixture_reports = []
    for fixture in conformance_fixtures():
        fixture_reports.append(_run_fixture(
            fixture,
            backend=backend,
            resolution=resolution,
            output_dir=output_dir,
        ))
    checks = {
        "cpp_extension_available": backend is not None,
        "all_stable_interior_face_ids_exact": bool(fixture_reports and all(item["metrics"]["stable_interior_face_id_agreement"] == 1.0 for item in fixture_reports)),
        "all_barycentric_errors": bool(fixture_reports and all(item["metrics"]["barycentric_max_error"] <= 1e-5 for item in fixture_reports)),
        "all_attribute_errors": bool(fixture_reports and all(item["metrics"]["attribute_max_error"] <= 1e-5 for item in fixture_reports)),
        "all_expected_ownership": bool(fixture_reports and all(item["expected_ownership_passed"] for item in fixture_reports)),
    }
    source_conformance = all(checks.values())
    report = {
        "schema_version": "v1.13",
        "stage": "rasterizer_source_algorithm_conformance",
        "status": "passed" if source_conformance else "failed",
        "official_source_signature": source_signature,
        "backend": backend_status,
        "backend_error": backend_error,
        "build": build_report,
        "thresholds": {
            "stable_interior_face_id_agreement": 1.0,
            "barycentric_max_error": 1e-5,
            "attribute_max_error": 1e-5,
        },
        "checks": checks,
        "fixtures": fixture_reports,
        "claims": {
            "can_claim_official_source_algorithm_conformance": source_conformance,
            "can_claim_cpp_cpu_backend_conformance": source_conformance and backend_status == "cpp_extension",
            "can_claim_cuda_runtime_numeric_parity": False,
        },
        "hard_failures": [name for name, passed in checks.items() if not passed],
        "claim_boundary": (
            "This compares a real Mac C++ extension against an independent translation of the vendored "
            "Hunyuan source contract on stable triangle interiors. Full edge coverage remains a separate "
            "functional-quality metric; this does not execute CUDA or prove CUDA floating-point parity."
        ),
    }
    _write_json(output_dir / "rasterizer_conformance_report_v1_13.json", report)
    return report


def conformance_fixtures() -> list[dict[str, Any]]:
    return [
        {
            "name": "single_triangle_gradient",
            "positions": np.asarray([
                [-0.85, -0.80, 0.10, 1.0],
                [0.85, -0.80, 0.10, 1.0],
                [0.00, 0.85, 0.10, 1.0],
            ]),
            "faces": np.asarray([[0, 1, 2]]),
            "attributes": np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            "expected_center_face": 1,
        },
        {
            "name": "overlapping_depth_layers",
            "positions": np.asarray([
                [-0.8, -0.8, 0.55, 1.0], [0.8, -0.8, 0.55, 1.0], [0.0, 0.8, 0.55, 1.0],
                [-0.8, -0.8, -0.45, 1.0], [0.8, -0.8, -0.45, 1.0], [0.0, 0.8, -0.45, 1.0],
            ]),
            "faces": np.asarray([[0, 1, 2], [3, 4, 5]]),
            "attributes": np.asarray([
                [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            ]),
            "expected_center_face": 2,
        },
        {
            "name": "perspective_correct_attributes",
            "positions": np.asarray([
                [-0.60, -0.55, 0.05, 0.75],
                [1.10, -0.90, 0.15, 1.40],
                [0.00, 1.35, 0.20, 1.75],
            ]),
            "faces": np.asarray([[0, 1, 2]]),
            "attributes": np.asarray([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]),
            "expected_center_face": 1,
        },
        {
            "name": "layered_feature_occlusion",
            "positions": np.asarray([
                [-0.9, -0.9, 0.35, 1.0], [0.9, -0.9, 0.35, 1.0], [0.9, 0.9, 0.35, 1.0], [-0.9, 0.9, 0.35, 1.0],
                [-0.32, -0.28, -0.25, 1.0], [0.32, -0.28, -0.25, 1.0], [0.0, 0.38, -0.25, 1.0],
            ]),
            "faces": np.asarray([[0, 1, 2], [0, 2, 3], [4, 5, 6]]),
            "attributes": np.asarray([
                [1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0],
                [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0],
            ]),
            "expected_center_face": 3,
        },
        {
            "name": "partially_clipped_triangle",
            "positions": np.asarray([
                [-1.35, -0.35, 0.0, 1.0], [0.40, -0.75, 0.0, 1.0], [-0.25, 1.20, 0.0, 1.0],
            ]),
            "faces": np.asarray([[0, 1, 2]]),
            "attributes": np.asarray([[1.0], [0.5], [0.0]]),
            "expected_center_face": 1,
        },
        {
            "name": "degenerate_triangle",
            "positions": np.asarray([
                [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0],
            ]),
            "faces": np.asarray([[0, 1, 2]]),
            "attributes": np.asarray([[1.0], [0.5], [0.0]]),
            "expected_center_face": 0,
        },
    ]


def _run_fixture(
    fixture: dict[str, Any],
    *,
    backend: Any | None,
    resolution: int,
    output_dir: Path,
) -> dict[str, Any]:
    positions = np.asarray(fixture["positions"], dtype=np.float64)
    faces = np.asarray(fixture["faces"], dtype=np.int64)
    attributes = np.asarray(fixture["attributes"], dtype=np.float64)
    oracle = rasterize_official_source_oracle(positions, faces, (resolution, resolution))
    oracle_attributes = interpolate_vertex_attributes(
        attributes,
        faces,
        oracle["face_indices"],
        oracle["barycentric"],
    )
    center = resolution // 2
    expected_passed = int(oracle["face_indices"][center, center]) == int(fixture["expected_center_face"])
    if backend is None:
        metrics = {
            "face_id_agreement": 0.0,
            "stable_interior_face_id_agreement": 0.0,
            "silhouette_iou": 0.0,
            "source_covered_backend_missing_pixel_count": int(np.count_nonzero(oracle["face_indices"])),
            "barycentric_max_error": float("inf"),
            "attribute_max_error": float("inf"),
        }
        backend_face = np.zeros_like(oracle["face_indices"])
        mismatch = oracle["face_indices"] > 0
    else:
        import torch

        pos_tensor = torch.from_numpy(positions.astype(np.float32))[None, ...]
        face_tensor = torch.from_numpy(faces.astype(np.int32))
        backend_face_tensor, backend_bary_tensor = backend.rasterize(
            pos_tensor,
            face_tensor,
            (resolution, resolution),
        )
        backend_face = backend_face_tensor.cpu().numpy().astype(np.int32)
        backend_bary = backend_bary_tensor.cpu().numpy().astype(np.float64)
        backend_attributes = backend.interpolate(
            torch.from_numpy(attributes.astype(np.float32))[None, ...],
            backend_face_tensor,
            backend_bary_tensor,
            face_tensor,
        )[0].cpu().numpy().astype(np.float64)
        oracle_mask = oracle["face_indices"] > 0
        backend_mask = backend_face > 0
        union = oracle_mask | backend_mask
        intersection = oracle_mask & backend_mask
        union_count = int(np.count_nonzero(union))
        silhouette_iou = 1.0 if union_count == 0 else float(np.count_nonzero(intersection) / union_count)
        stable_interior = oracle_mask & (np.min(oracle["barycentric"], axis=2) > 1e-5)
        same_covered = stable_interior & backend_mask & (oracle["face_indices"] == backend_face)
        mismatch = oracle["face_indices"] != backend_face
        bary_error = float(np.max(np.abs(oracle["barycentric"][same_covered] - backend_bary[same_covered]))) if np.any(same_covered) else 0.0
        attribute_error = float(np.max(np.abs(oracle_attributes[same_covered] - backend_attributes[same_covered]))) if np.any(same_covered) else 0.0
        metrics = {
            "face_id_agreement": round(float(np.mean(oracle["face_indices"] == backend_face)), 8),
            "stable_interior_face_id_agreement": round(
                float(np.mean(oracle["face_indices"][stable_interior] == backend_face[stable_interior]))
                if np.any(stable_interior) else 1.0,
                8,
            ),
            "silhouette_iou": round(silhouette_iou, 8),
            "source_covered_backend_missing_pixel_count": int(np.count_nonzero(oracle_mask & ~backend_mask)),
            "boundary_face_mismatch_pixel_count": int(np.count_nonzero(mismatch & ~stable_interior)),
            "barycentric_max_error": bary_error,
            "attribute_max_error": attribute_error,
        }
        expected_passed = expected_passed and int(backend_face[center, center]) == int(fixture["expected_center_face"])

    fixture_dir = output_dir / fixture["name"]
    fixture_dir.mkdir(parents=True, exist_ok=True)
    _save_face_map(oracle["face_indices"], fixture_dir / "oracle_face_id.png")
    _save_face_map(backend_face, fixture_dir / "backend_face_id.png")
    Image.fromarray((mismatch.astype(np.uint8) * 255), mode="L").save(fixture_dir / "face_id_mismatch.png")
    return {
        "name": fixture["name"],
        "metrics": metrics,
        "expected_center_face": int(fixture["expected_center_face"]),
        "expected_ownership_passed": bool(expected_passed),
        "covered_pixel_count": int(np.count_nonzero(oracle["face_indices"])),
        "outputs": {
            "oracle_face_id": _display_path(fixture_dir / "oracle_face_id.png"),
            "backend_face_id": _display_path(fixture_dir / "backend_face_id.png"),
            "mismatch": _display_path(fixture_dir / "face_id_mismatch.png"),
        },
    }


def _screen_vertices(positions: np.ndarray, *, width: int, height: int) -> np.ndarray:
    ndc = positions[:, :3] / positions[:, 3:4]
    return np.column_stack((
        (ndc[:, 0] * 0.5 + 0.5) * (width - 1) + 0.5,
        (0.5 + 0.5 * ndc[:, 1]) * (height - 1) + 0.5,
        ndc[:, 2] * 0.49999 + 0.5,
    ))


def _barycentric_2d(triangle: np.ndarray, point: np.ndarray) -> np.ndarray:
    a, b, c = triangle
    area = _signed_area2(a, b, c)
    if area == 0.0:
        return np.asarray([-1.0, -1.0, -1.0])
    beta = _signed_area2(a, point, c) / area
    gamma = _signed_area2(a, b, point) / area
    return np.asarray([1.0 - beta - gamma, beta, gamma], dtype=np.float64)


def _barycentric_2d_float32(triangle: np.ndarray, point: np.ndarray) -> np.ndarray:
    a, b, c = np.asarray(triangle, dtype=np.float32)
    point = np.asarray(point, dtype=np.float32)
    area = _signed_area2_float32(a, b, c)
    if area == np.float32(0.0):
        return np.asarray([-1.0, -1.0, -1.0], dtype=np.float32)
    beta = np.float32(_signed_area2_float32(a, point, c) * np.float32(1.0 / area))
    gamma = np.float32(_signed_area2_float32(a, b, point) * np.float32(1.0 / area))
    alpha = np.float32(np.float32(1.0) - beta - gamma)
    return np.asarray([alpha, beta, gamma], dtype=np.float32)


def _signed_area2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((c[0] - a[0]) * (b[1] - a[1]) - (b[0] - a[0]) * (c[1] - a[1]))


def _signed_area2_float32(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.float32:
    return np.float32(
        np.float32(c[0] - a[0]) * np.float32(b[1] - a[1])
        - np.float32(b[0] - a[0]) * np.float32(c[1] - a[1])
    )


def _official_source_signature() -> dict[str, Any]:
    digest = hashlib.sha256()
    files = []
    for path in OFFICIAL_SOURCES:
        payload = path.read_bytes()
        digest.update(path.name.encode("utf-8"))
        digest.update(payload)
        files.append({"path": _display_path(path), "sha256": hashlib.sha256(payload).hexdigest()})
    return {"combined_sha256": digest.hexdigest(), "files": files}


def _save_face_map(face_indices: np.ndarray, path: Path) -> None:
    face_indices = np.asarray(face_indices, dtype=np.int64)
    image = np.zeros((*face_indices.shape, 3), dtype=np.uint8)
    covered = face_indices > 0
    ids = face_indices[covered]
    image[covered] = np.column_stack(((ids * 67) % 255, (ids * 131) % 255, (ids * 193) % 255)).astype(np.uint8)
    Image.fromarray(image, mode="RGB").save(path)


def _display_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
