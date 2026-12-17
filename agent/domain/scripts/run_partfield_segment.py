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

from src.lowpoly_paper.partfield_mc.mesh_io import load_triangle_mesh  # noqa: E402
from src.lowpoly_paper.partfield_mc.partfield_runner import (  # noqa: E402
    PartFieldRunConfig,
    run_partfield,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run NVIDIA PartField and publish stable segmentation artifacts.")
    parser.add_argument("--input-mesh", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--partfield-repo", type=Path, default=Path(os.environ.get("PARTFIELD_HOME", "/opt/PartField")))
    parser.add_argument("--checkpoint", type=Path, default=Path(os.environ.get("PARTFIELD_CHECKPOINT", "/opt/PartField/model/model_objaverse.ckpt")))
    parser.add_argument("--clusters", type=int, default=10)
    parser.add_argument("--clustering", choices=("agglo", "kmeans"), default="agglo")
    parser.add_argument("--adjacency", choices=("naive", "mst"), default="mst")
    parser.add_argument("--n-point-per-face", type=int, default=200)
    parser.add_argument("--n-sample-each", type=int, default=3000)
    parser.add_argument("--preprocess-mesh", type=_parse_bool, default=False)
    parser.add_argument("--up-axis", choices=("x", "y", "z"), default="y")
    parser.add_argument("--force", type=_parse_bool, default=False)
    args = parser.parse_args(argv)

    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        artifacts = run_partfield(
            args.input_mesh,
            args.output_dir,
            PartFieldRunConfig(
                repo=args.partfield_repo,
                checkpoint=args.checkpoint,
                clusters=args.clusters,
                clustering=args.clustering,
                adjacency=args.adjacency,
                n_point_per_face=args.n_point_per_face,
                n_sample_each=args.n_sample_each,
                preprocess_mesh=args.preprocess_mesh,
                up_axis=args.up_axis,
                force=args.force,
            ),
        )
        segmentation = args.output_dir / "segmentation"
        reports = args.output_dir / "reports"
        segmentation.mkdir(exist_ok=True)
        reports.mkdir(exist_ok=True)
        normalized = segmentation / "partfield_normalized_mesh.ply"
        labels_path = segmentation / "partfield_labels.npy"
        shutil.copy2(artifacts.normalized_mesh, normalized)
        shutil.copy2(artifacts.labels_path, labels_path)
        colored = segmentation / "partfield_segmented.ply"
        if artifacts.colored_segmentation and artifacts.colored_segmentation.is_file():
            shutil.copy2(artifacts.colored_segmentation, colored)

        mesh = load_triangle_mesh(normalized)
        labels = np.asarray(np.load(labels_path), dtype=np.int64).reshape(-1)
        if len(labels) != len(mesh.faces):
            raise ValueError(f"PartField label count {len(labels)} does not match normalized face count {len(mesh.faces)}")
        ids = sorted(int(value) for value in np.unique(labels))
        parts = [
            {
                "part_id": f"partfield_{segment_id:03d}",
                "segment_id": segment_id,
                "semantic_label": "unknown",
                "face_ids": np.flatnonzero(labels == segment_id).astype(int).tolist(),
                "face_count": int(np.sum(labels == segment_id)),
                "face_index_space": "partfield_normalized_mesh",
            }
            for segment_id in ids
        ]
        report = {
            "schema_version": "1.0",
            "stage": "partfield_segmentation",
            "status": "passed" if len(parts) >= 2 else "failed_quality_gate",
            "algorithm": "nvidia_partfield_feature_field_agglomerative_clustering",
            "job_id": artifacts.job_id,
            "class_agnostic": True,
            "semantic_names_are_heuristic": False,
            "source_mesh": str(args.input_mesh),
            "normalized_face_count": int(len(mesh.faces)),
            "part_count": len(parts),
            "parts": parts,
            "quality": {
                "can_claim_partfield_executed": True,
                "can_claim_class_agnostic_part_decomposition": len(parts) >= 2,
                "can_claim_semantic_part_segments": False,
                "commercial_use_permitted": False,
            },
            "license": "NVIDIA PartField non-commercial research and education only",
        }
        part_segments = reports / "partfield_part_segments.json"
        part_segments.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        _write_result(
            args.output_dir,
            report,
            {
                "normalized_mesh": "segmentation/partfield_normalized_mesh.ply",
                "labels": "segmentation/partfield_labels.npy",
                "part_segments": "reports/partfield_part_segments.json",
                **({"segmented_mesh": "segmentation/partfield_segmented.ply"} if colored.is_file() else {}),
            },
        )
    except Exception as exc:
        print(f"segment.partfield failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, received {value!r}")


def _write_result(output_dir: Path, report: dict, artifacts: dict[str, str]) -> None:
    (output_dir / "tool_result.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "tool": "segment.partfield",
                "status": "succeeded" if report["status"] == "passed" else "succeeded_diagnostic",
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
