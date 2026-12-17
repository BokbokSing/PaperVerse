from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .hunyuan_cpu_custom_rasterizer import build_edge_robust_cpu_custom_rasterizer_module
from .rasterizer_conformance import (
    ROOT,
    interpolate_vertex_attributes,
    rasterize_official_source_oracle,
)


def run_texture_roundtrip_conformance(
    output_dir: Path | str,
    *,
    resolution: int = 96,
    build_root: Path | str | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    build_root = Path(build_root) if build_root else ROOT / "artifacts/hunyuan3d_paint/cpu_custom_rasterizer"
    try:
        backend, build_report = build_edge_robust_cpu_custom_rasterizer_module(
            build_root=Path(build_root).with_name("edge_robust_cpu_custom_rasterizer"),
        )
        backend_error = ""
    except Exception as exc:
        backend = None
        build_report = {}
        backend_error = f"{type(exc).__name__}: {exc}"

    uv_report = _run_uv_fixture(backend, resolution=resolution)
    layered_report = _run_layered_part_fixture(backend, resolution=resolution)
    checks = {
        "cpp_extension_available": backend is not None,
        "uv_max_error": uv_report["metrics"]["uv_max_error"] <= 1e-5,
        "checker_color_max_error": uv_report["metrics"]["checker_color_max_error"] <= 1.0 / 255.0,
        "shared_edge_seam_error": uv_report["metrics"]["shared_edge_seam_color_error"] <= 1.0 / 255.0,
        "occlusion_ownership_accuracy": layered_report["metrics"]["occlusion_ownership_accuracy"] == 1.0,
        "cross_part_leakage_zero": layered_report["metrics"]["cross_part_leakage_pixel_count"] == 0,
        "shared_edge_coverage_complete": uv_report["metrics"]["coverage_hole_pixel_count"] == 0,
        "layered_surface_coverage_complete": layered_report["metrics"]["coverage_hole_pixel_count"] == 0,
    }
    passed = all(checks.values())
    report = {
        "schema_version": "v1.13",
        "stage": "texture_roundtrip_conformance",
        "status": "passed" if passed else "failed",
        "backend_error": backend_error,
        "backend": "mac_edge_robust_cpp_extension" if backend is not None else "unavailable",
        "build": build_report,
        "thresholds": {
            "uv_max_error": 1e-5,
            "checker_color_max_error": 1.0 / 255.0,
            "shared_edge_seam_color_error": 1.0 / 255.0,
            "occlusion_ownership_accuracy": 1.0,
            "cross_part_leakage_pixel_count": 0,
            "coverage_hole_pixel_count": 0,
        },
        "checks": checks,
        "fixtures": {
            "uv_checker_roundtrip": uv_report,
            "layered_surface_part_ownership": layered_report,
        },
        "claims": {
            "can_claim_texture_roundtrip_conformance": passed,
            "can_claim_zero_synthetic_cross_part_leakage": checks["cross_part_leakage_zero"],
            "can_claim_real_object_texture_quality": False,
        },
        "hard_failures": [name for name, value in checks.items() if not value],
        "claim_boundary": (
            "Synthetic analytical fixtures validate interpolation, seams, occlusion, and ownership. "
            "They do not replace the real-object six-view product texture gate."
        ),
    }
    _write_json(output_dir / "texture_roundtrip_conformance_report_v1_13.json", report)
    return report


def _run_uv_fixture(backend: Any | None, *, resolution: int) -> dict[str, Any]:
    positions = np.asarray([
        [-0.86, -0.86, 0.0, 1.0], [0.86, -0.86, 0.0, 1.0],
        [0.86, 0.86, 0.0, 1.0], [-0.86, 0.86, 0.0, 1.0],
    ], dtype=np.float64)
    faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    uv = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    oracle = rasterize_official_source_oracle(positions, faces, (resolution, resolution))
    oracle_uv = interpolate_vertex_attributes(uv, faces, oracle["face_indices"], oracle["barycentric"])
    oracle_color = _checker_color(oracle_uv)
    if backend is None:
        return {"metrics": {
            "uv_max_error": float("inf"),
            "checker_color_max_error": float("inf"),
            "shared_edge_seam_color_error": float("inf"),
            "covered_pixel_count": int(np.count_nonzero(oracle["face_indices"])),
            "coverage_hole_pixel_count": int(np.count_nonzero(oracle["face_indices"])),
        }}
    import torch

    pos = torch.from_numpy(positions.astype(np.float32))[None, ...]
    tri = torch.from_numpy(faces.astype(np.int32))
    findices, barycentric = backend.rasterize(pos, tri, (resolution, resolution))
    backend_uv = backend.interpolate(
        torch.from_numpy(uv.astype(np.float32))[None, ...],
        findices,
        barycentric,
        tri,
    )[0].cpu().numpy().astype(np.float64)
    backend_color = _checker_color(backend_uv)
    covered = oracle["face_indices"] > 0
    backend_covered = findices.cpu().numpy() > 0
    jointly_covered = covered & backend_covered
    uv_error = float(np.max(np.abs(oracle_uv[jointly_covered] - backend_uv[jointly_covered]))) if np.any(jointly_covered) else 0.0
    color_error = float(np.max(np.abs(oracle_color[jointly_covered] - backend_color[jointly_covered]))) if np.any(jointly_covered) else 0.0
    yy, xx = np.indices((resolution, resolution))
    seam_band = jointly_covered & (np.abs(xx - yy) <= 1)
    seam_error = float(np.max(np.abs(oracle_color[seam_band] - backend_color[seam_band]))) if np.any(seam_band) else 0.0
    return {
        "metrics": {
            "uv_max_error": uv_error,
            "checker_color_max_error": color_error,
            "shared_edge_seam_color_error": seam_error,
            "covered_pixel_count": int(np.count_nonzero(covered)),
            "coverage_hole_pixel_count": int(np.count_nonzero(covered & ~backend_covered)),
        },
    }


def _run_layered_part_fixture(backend: Any | None, *, resolution: int) -> dict[str, Any]:
    positions = np.asarray([
        [-0.90, -0.90, 0.45, 1.0], [0.90, -0.90, 0.45, 1.0], [0.90, 0.90, 0.45, 1.0], [-0.90, 0.90, 0.45, 1.0],
        [-0.36, -0.32, -0.35, 1.0], [0.36, -0.32, -0.35, 1.0], [0.0, 0.42, -0.35, 1.0],
    ], dtype=np.float64)
    faces = np.asarray([[0, 1, 2], [0, 2, 3], [4, 5, 6]], dtype=np.int64)
    oracle = rasterize_official_source_oracle(positions, faces, (resolution, resolution))
    if backend is None:
        return {"metrics": {
            "occlusion_ownership_accuracy": 0.0,
            "cross_part_leakage_pixel_count": -1,
            "coverage_hole_pixel_count": int(np.count_nonzero(oracle["face_indices"])),
        }}
    import torch

    findices, _ = backend.rasterize(
        torch.from_numpy(positions.astype(np.float32))[None, ...],
        torch.from_numpy(faces.astype(np.int32)),
        (resolution, resolution),
    )
    backend_faces = findices.cpu().numpy().astype(np.int32)
    covered = oracle["face_indices"] > 0
    backend_covered = backend_faces > 0
    jointly_covered = covered & backend_covered
    ownership_accuracy = float(np.mean(oracle["face_indices"][jointly_covered] == backend_faces[jointly_covered])) if np.any(jointly_covered) else 1.0
    oracle_part = np.where(oracle["face_indices"] == 3, 2, np.where(oracle["face_indices"] > 0, 1, 0))
    backend_part = np.where(backend_faces == 3, 2, np.where(backend_faces > 0, 1, 0))
    leakage = int(np.count_nonzero(jointly_covered & (oracle_part != backend_part)))
    center = resolution // 2
    return {
        "metrics": {
            "occlusion_ownership_accuracy": round(ownership_accuracy, 8),
            "cross_part_leakage_pixel_count": leakage,
            "coverage_hole_pixel_count": int(np.count_nonzero(covered & ~backend_covered)),
            "foreground_part_at_center": int(backend_part[center, center]),
            "expected_foreground_part_at_center": 2,
        },
    }


def _checker_color(uv: np.ndarray, frequency: int = 8) -> np.ndarray:
    cells = (np.floor(np.clip(uv[..., 0], 0.0, 0.999999) * frequency) + np.floor(np.clip(uv[..., 1], 0.0, 0.999999) * frequency)).astype(np.int64)
    value = (cells % 2).astype(np.float64)
    return np.stack((value, 1.0 - value, np.full_like(value, 0.25)), axis=-1)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
