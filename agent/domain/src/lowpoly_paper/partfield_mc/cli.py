from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from .pipeline import PipelineConfig, run_pipeline, run_postprocess


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Run NVIDIA PartField on a mesh, fit one cuboid per segment, "
            "and bake the original detailed texture to a Minecraft-style model."
        )
    )
    p.add_argument("input", help="Input GLB/OBJ model")
    p.add_argument("-o", "--output", default="partfield_mc_output")
    p.add_argument("--partfield-repo", default="./PartField")
    p.add_argument("--checkpoint", default="./PartField/model/model_objaverse.ckpt")
    p.add_argument("--clusters", type=int, default=10, help="1: skip PartField and fit one global AABB; >=2: requested PartField part count")
    p.add_argument("--clustering", choices=("agglo", "kmeans"), default="agglo")
    p.add_argument("--adjacency", choices=("naive", "mst"), default="mst")
    p.add_argument("--n-point-per-face", type=int, default=500)
    p.add_argument("--n-sample-each", type=int, default=5000)
    p.add_argument("--preprocess-mesh", action="store_true")
    p.add_argument("--up-axis", choices=("x", "y", "z"), default="y")
    p.add_argument(
        "--fit-mode",
        choices=("obb", "aabb", "shared"),
        default="obb",
        help=(
            "obb: each part rotates independently; aabb: all parts use world axes; "
            "shared: all parts share one model-level rotation"
        ),
    )
    p.add_argument("--min-area-ratio", type=float, default=0.0)
    p.add_argument("--min-faces", type=int, default=4)
    p.add_argument("--grid-divisions", type=int, default=0, help="0 disables MC grid snapping; try 32")
    p.add_argument("--category", choices=("generic", "auto", "animal", "person"), default="generic")
    p.add_argument("--forward-axis", choices=("auto", "+x", "-x", "+z", "-z"), default="auto")
    p.add_argument(
        "--resolve-overlaps",
        action="store_true",
        help="Move smaller parallel cuboids outward until they no longer intersect",
    )
    p.add_argument(
        "--part-gap-ratio",
        type=float,
        default=0.0,
        help="Gap as a fraction of the model longest side; try 0.003 to 0.01",
    )
    p.add_argument("--face-resolution", type=int, default=64)
    p.add_argument("--surface-samples", type=int, default=500000)
    p.add_argument("--palette-size", type=int, default=0)
    p.add_argument("--texture-filter", choices=("nearest", "bilinear"), default="bilinear")
    p.add_argument("--uv-wrap", choices=("repeat", "clamp"), default="repeat")
    p.add_argument("--padding", type=int, default=1)
    p.add_argument("--face-shading", action="store_true")
    p.add_argument(
        "--obj-mode",
        choices=("merged", "separate", "surface", "all"),
        default="merged",
        help=(
            "OBJ output: merged keeps all faces in one OBJ; separate writes one OBJ per part; "
            "surface writes one merged OBJ and removes fully covered internal faces; all writes all three"
        ),
    )
    p.add_argument("--force", action="store_true", help="Delete cached PartField outputs and rerun")
    p.add_argument("--postprocess-only", action="store_true")
    p.add_argument("--normalized-mesh", help="PartField exp_results/.../input_UID_0.ply")
    p.add_argument("--labels", help="PartField cluster_out/UID_0_NN.npy")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = PipelineConfig(
        partfield_repo=Path(args.partfield_repo),
        checkpoint=Path(args.checkpoint),
        clusters=args.clusters,
        clustering=args.clustering,
        adjacency=args.adjacency,
        n_point_per_face=args.n_point_per_face,
        n_sample_each=args.n_sample_each,
        preprocess_mesh=args.preprocess_mesh,
        up_axis=args.up_axis,
        fit_mode=args.fit_mode,
        min_area_ratio=args.min_area_ratio,
        min_faces=args.min_faces,
        grid_divisions=args.grid_divisions,
        category=args.category,
        forward_axis=args.forward_axis,
        resolve_overlaps=args.resolve_overlaps,
        part_gap_ratio=args.part_gap_ratio,
        face_resolution=args.face_resolution,
        surface_samples=args.surface_samples,
        palette_size=args.palette_size,
        texture_filter=args.texture_filter,
        uv_wrap=args.uv_wrap,
        padding=args.padding,
        face_shading=args.face_shading,
        obj_mode=args.obj_mode,
        force=args.force,
    )
    try:
        if args.postprocess_only:
            if not args.normalized_mesh or not args.labels:
                raise ValueError("--postprocess-only requires --normalized-mesh and --labels")
            result = run_postprocess(
                args.input,
                args.output,
                args.normalized_mesh,
                args.labels,
                config,
            )
        else:
            result = run_pipeline(args.input, args.output, config)
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: external command failed with code {exc.returncode}", file=sys.stderr)
        return exc.returncode or 1
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    return 0
