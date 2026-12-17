#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.partfield_mc.mesh_io import rotation_to_y_up  # noqa: E402
from src.lowpoly_paper.partfield_mc.pipeline import PipelineConfig, run_pipeline, run_postprocess  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit textured MC cuboids from terminal PartField artifacts.")
    parser.add_argument("--source-mesh", type=Path, required=True)
    parser.add_argument("--normalized-mesh", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--clusters", type=int, default=10, help="1 skips PartField and fits one global AABB")
    parser.add_argument("--fit-mode", choices=("obb", "aabb", "shared"), default="aabb")
    parser.add_argument("--grid-divisions", type=int, default=32)
    parser.add_argument("--category", choices=("generic", "auto", "animal", "person"), default="generic")
    parser.add_argument("--face-resolution", type=int, default=64)
    parser.add_argument("--surface-samples", type=int, default=300000)
    parser.add_argument("--palette-size", type=int, default=0)
    parser.add_argument("--up-axis", choices=("x", "y", "z"), default="y")
    parser.add_argument("--resolve-overlaps", type=_parse_bool, default=False)
    parser.add_argument("--part-gap-ratio", type=float, default=0.0)
    args = parser.parse_args(argv)

    try:
        work = args.output_dir / "partfield_mc_work"
        config = PipelineConfig(
            partfield_repo=Path(os.environ.get("PARTFIELD_HOME", "/opt/PartField")),
            checkpoint=Path(os.environ.get("PARTFIELD_CHECKPOINT", "/opt/PartField/model/model_objaverse.ckpt")),
            clusters=args.clusters,
            up_axis=args.up_axis,
            fit_mode=args.fit_mode,
            grid_divisions=args.grid_divisions,
            category=args.category,
            resolve_overlaps=args.resolve_overlaps,
            part_gap_ratio=args.part_gap_ratio,
            face_resolution=args.face_resolution,
            surface_samples=args.surface_samples,
            palette_size=args.palette_size,
            obj_mode="surface" if args.fit_mode == "aabb" else "merged",
        )
        if args.clusters == 1:
            result = run_pipeline(args.source_mesh, work, config)
        else:
            if args.normalized_mesh is None or args.labels is None:
                raise ValueError("clusters >= 2 requires --normalized-mesh and --labels from segment.partfield")
            result = run_postprocess(
                args.source_mesh,
                work,
                args.normalized_mesh,
                args.labels,
                config,
            )
        model = args.output_dir / "model"
        reports = args.output_dir / "reports"
        model.mkdir(parents=True, exist_ok=True)
        reports.mkdir(parents=True, exist_ok=True)
        metadata = json.loads(Path(result.parts_json).read_text(encoding="utf-8"))
        transform = _inverse_normalization_transform(metadata, args.up_axis)

        obj = model / "partfield_mc_abstract_mesh.obj"
        glb = model / "partfield_mc_abstract_mesh.glb"
        _transform_obj(Path(result.obj), obj, transform)
        _transform_glb(Path(result.glb), glb, transform)
        shutil.copy2(work / "mc_model.mtl", model / "mc_model.mtl")
        shutil.copy2(Path(result.texture), model / "mc_texture.png")
        metadata["canonicalization"] = {
            "source_coordinate_frame_restored": True,
            "normalized_to_source_transform": transform.tolist(),
        }
        metadata["quality"] = {
            "claim_level": "diagnostic",
            "class_agnostic_parts": True,
            "semantic_names_are_heuristic": args.category != "generic",
            "commercial_use_permitted": False,
        }
        parts_report = reports / "partfield_mc_parts.json"
        parts_report.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        report = {
            "schema_version": "1.0",
            "stage": "partfield_mc_abstraction",
            "status": "succeeded_diagnostic",
            "algorithm": "partfield_segment_cuboid_fit_textured_surface",
            "part_count": result.part_count,
            "partfield_skipped": args.clusters == 1,
            "fit_mode": args.fit_mode,
            "grid_divisions": args.grid_divisions,
            "source_coordinate_frame_restored": True,
            "artifact_output_written": True,
            "product_output_written": False,
            "fabrication_ready": False,
            "license": "NVIDIA PartField non-commercial research and education only",
        }
        (reports / "partfield_mc_quality.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _write_result(
            args.output_dir,
            report,
            {
                "partfield_mesh": "model/partfield_mc_abstract_mesh.obj",
                "partfield_mesh_glb": "model/partfield_mc_abstract_mesh.glb",
                "partfield_texture": "model/mc_texture.png",
                "parts": "reports/partfield_mc_parts.json",
            },
        )
    except Exception as exc:
        print(f"abstract.partfield_mc failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, received {value!r}")


def _inverse_normalization_transform(metadata: dict, up_axis: str) -> np.ndarray:
    normalization = metadata.get("normalization") or {}
    center = np.asarray(normalization.get("center"), dtype=np.float64)
    scale = float(normalization.get("scale"))
    if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("PartField metadata has an invalid normalization transform")
    normalized_to_y_up = np.eye(4, dtype=np.float64)
    normalized_to_y_up[:3, :3] /= scale
    normalized_to_y_up[:3, 3] = center
    return np.linalg.inv(rotation_to_y_up(up_axis)) @ normalized_to_y_up


def _transform_obj(source: Path, target: Path, transform: np.ndarray) -> None:
    lines: list[str] = []
    for raw in source.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw.split()
        if parts[:1] == ["v"] and len(parts) >= 4:
            point = transform @ np.asarray([float(parts[1]), float(parts[2]), float(parts[3]), 1.0])
            raw = "v " + " ".join(f"{float(value):.9g}" for value in point[:3])
        lines.append(raw)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _transform_glb(source: Path, target: Path, transform: np.ndarray) -> None:
    import trimesh

    scene = trimesh.load(source, force="scene", process=False)
    scene.apply_transform(transform)
    payload = scene.export(file_type="glb")
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("PartField MC GLB export was empty")
    target.write_bytes(payload)


def _write_result(output_dir: Path, report: dict, artifacts: dict[str, str]) -> None:
    (output_dir / "tool_result.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "tool": "abstract.partfield_mc",
                "status": "succeeded_diagnostic",
                "artifacts": artifacts,
                "report": report,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
