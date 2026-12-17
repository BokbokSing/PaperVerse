#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.house_v22_tools import evaluate_bundle  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a portable house v22 compiler bundle.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = evaluate_bundle(args.bundle, args.image, args.output_dir)
    except Exception as exc:
        print(f"quality.house_review failed: {exc}", file=sys.stderr)
        return 1
    # A completed quality inspection is a successful ToolJob even when its
    # quality gate fails. The report carries that gate result so AgentD can
    # still run product.package and the Product BFF can request human review.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
