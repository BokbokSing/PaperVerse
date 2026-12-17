#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.cuda_algorithm_conformance import run_cuda_algorithm_conformance_suite  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local Hunyuan CUDA-algorithm conformance without a CUDA device.")
    parser.add_argument("--object-id", required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "artifacts/hunyuan3d_2mv")
    parser.add_argument("--paint-run-dir", action="append", type=Path, default=[])
    parser.add_argument("--resolution", type=int, default=96)
    args = parser.parse_args()
    report = run_cuda_algorithm_conformance_suite(
        args.object_id,
        output_root=args.output_root,
        paint_run_dirs=args.paint_run_dir or None,
        resolution=args.resolution,
    )
    print(json.dumps({
        "status": report["status"],
        "claims": report["claims"],
        "hard_failures": report["hard_failures"],
        "outputs": report["outputs"],
    }, ensure_ascii=False))
    return 0 if report["claims"]["can_claim_mac_functional_parity"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
