#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
from pathlib import Path


PROJECT_ROOT = Path(
    os.environ.get("LOWPOLY_PROJECT_ROOT", Path(__file__).resolve().parents[3])
).resolve()
DEFAULT_VENDOR = PROJECT_ROOT / "vendor" / "Hunyuan3D-Part" / "P3-SAM"
DEFAULT_WEIGHT = PROJECT_ROOT / "vendor" / "hunyuan3d_models" / "Hunyuan3D-Part" / "p3sam" / "p3sam.safetensors"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the official P3-SAM automatic mask algorithm on CUDA and export face-indexed evidence.")
    parser.add_argument("--input-mesh", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vendor-root", type=Path, default=DEFAULT_VENDOR)
    parser.add_argument("--weight", type=Path, default=DEFAULT_WEIGHT)
    parser.add_argument("--point-num", type=int, default=100000)
    parser.add_argument("--prompt-num", type=int, default=400)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    import numpy as np
    import torch
    import trimesh

    if not torch.cuda.is_available():
        raise SystemExit("P3-SAM CUDA runner requires torch.cuda.is_available() == true")
    for path in (args.input_mesh, args.vendor_root, args.weight):
        if not path.exists():
            raise SystemExit(f"required P3-SAM input is missing: {path}")
    demo_root = args.vendor_root / "demo"
    if str(args.vendor_root) not in sys.path:
        sys.path.insert(0, str(args.vendor_root))
    if str(demo_root) not in sys.path:
        sys.path.insert(0, str(demo_root))
    module = _load_module(demo_root / "auto_mask.py")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    mesh = _load_source_mesh(args.input_mesh, trimesh)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise SystemExit("input mesh has no usable faces")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = module.AutoMask(str(args.weight))
    aabb, face_ids, cleaned_mesh = model.predict_aabb(
        mesh,
        save_path=str(args.output_dir),
        point_num=args.point_num,
        prompt_num=args.prompt_num,
        threshold=args.threshold,
        post_process=0,
        save_mid_res=1,
        show_info=1,
        seed=args.seed,
        is_parallel=0,
        # Face ids are a cross-tool contract: abstract.plan consumes them
        # against the original Hunyuan mesh.  P3-SAM's optional clean_mesh
        # path calls mesh.process(True), which can delete/reindex faces.
        clean_mesh_flag=0,
    )
    face_ids = np.asarray(face_ids, dtype=np.int64)
    if len(face_ids) != len(cleaned_mesh.faces):
        raise SystemExit("P3-SAM face label count does not match the cleaned mesh")
    unique_ids = [int(value) for value in np.unique(face_ids) if int(value) >= 0]
    parts = [
        {
            "part_id": f"part_{part_id:03d}",
            "raw_label": part_id,
            # The downstream papercraft contract calls these source-mesh
            # indices face_ids. Keep face_indices as an explicit compatibility
            # alias for consumers of the initial P3 runner output.
            "face_ids": np.where(face_ids == part_id)[0].astype(int).tolist(),
            "face_indices": np.where(face_ids == part_id)[0].astype(int).tolist(),
            "face_count": int(np.sum(face_ids == part_id)),
        }
        for part_id in unique_ids
    ]
    unassigned_face_count = int(np.sum(face_ids < 0))
    part_aware_passed = 2 <= len(parts) <= 128 and unassigned_face_count == 0
    report = {
        "schema_version": "1.0",
        "stage": "p3sam_cuda_official",
        "status": "succeeded",
        "source_mesh": str(args.input_mesh.resolve()),
        "face_count": int(len(face_ids)),
        "part_count": len(parts),
        "unassigned_face_count": unassigned_face_count,
        "parts": parts,
        "aabb_count": len(aabb),
        "quality": {
            "status": "passed" if part_aware_passed else "failed_quality_gate",
            "part_count": len(parts),
            "face_count": int(len(face_ids)),
            "unassigned_face_count": unassigned_face_count,
            "can_claim_part_aware_mesh_segments": part_aware_passed,
            # Automatic masks are geometric parts. Semantic names require a
            # separate visual/semantic evidence stage.
            "can_claim_semantic_part_segments": False,
        },
        "provenance": {
            "algorithm": "official_p3sam_demo_auto_mask",
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "weight": str(args.weight.resolve()),
            "seed": args.seed,
        },
    }
    (args.output_dir / "part_segments.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    cleaned_mesh.export(args.output_dir / "p3sam_cleaned_mesh.glb")
    print(json.dumps({"status": "succeeded", "part_count": len(parts), "output": str(args.output_dir.resolve())}))
    return 0


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location("lowpoly_official_p3sam_auto_mask", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import official P3-SAM runner: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_source_mesh(path: Path, trimesh_module=None):
    """Load a mesh without changing source face order or cardinality."""
    if trimesh_module is None:
        import trimesh as trimesh_module

    return trimesh_module.load(path, force="mesh", process=False)


if __name__ == "__main__":
    raise SystemExit(main())
