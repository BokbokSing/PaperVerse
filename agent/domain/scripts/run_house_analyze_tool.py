#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.house_v22_tools import analyze_image  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze and route one house image to a v22 architecture strategy.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--title", default="")
    parser.add_argument("--strategy-hint", default="")
    args = parser.parse_args()
    try:
        analyze_image(args.image, args.output_dir, title=args.title, strategy_hint=args.strategy_hint)
    except Exception as exc:
        print(f"architecture.house_analyze failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
