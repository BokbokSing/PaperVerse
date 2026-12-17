from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Generate multi-view face-id projection evidence for a processed OBJ.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=160)
    return parser.parse_args(argv)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.lowpoly_paper.mesh import read_obj
    from src.lowpoly_paper.multiview import write_multiview_face_id

    args = parse_args()
    mesh = read_obj(Path(args.input))
    report = write_multiview_face_id(
        mesh,
        Path(args.output_dir),
        Path(args.report),
        view_count=args.views,
        resolution=args.resolution,
    )
    print(json.dumps({"stage": "multiview_face_id", "view_count": report["view_count"], "report": args.report}))


if __name__ == "__main__":
    main()
