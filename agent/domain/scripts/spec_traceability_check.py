from __future__ import annotations

import sys
from pathlib import Path


REQUIRED_FILES = [
    ".gitignore",
    ".env.example",
    "pyproject.toml",
    "README.md",
    "src/lowpoly_paper/__init__.py",
    "src/lowpoly_paper/config.py",
    "src/lowpoly_paper/api_client.py",
    "src/lowpoly_paper/artifacts.py",
    "src/lowpoly_paper/blender_runner.py",
    "src/lowpoly_paper/mesh.py",
    "src/lowpoly_paper/unfold.py",
    "src/lowpoly_paper/exporters.py",
    "src/lowpoly_paper/quality.py",
    "src/lowpoly_paper/image_to_3d.py",
    "src/lowpoly_paper/jobs.py",
    "src/lowpoly_paper/server.py",
    "src/lowpoly_paper/static/index.html",
    "src/lowpoly_paper/static/styles.css",
    "src/lowpoly_paper/static/app.js",
    "scripts/blender_pipeline.py",
    "scripts/spec_traceability_check.py",
    "tests/test_mesh_unfold.py",
]

REQUIRED_SYMBOLS = {
    "src/lowpoly_paper/api_client.py": ["ExternalProviderClient", "generate_image"],
    "src/lowpoly_paper/blender_runner.py": ["BlenderRunner", "process_model"],
    "src/lowpoly_paper/image_to_3d.py": ["StableFast3DRunner", "generate"],
    "src/lowpoly_paper/unfold.py": ["unfold_mesh", "edge-unfolding-greedy-overlap-free-v1"],
    "src/lowpoly_paper/server.py": ["/api/jobs/image", "/api/jobs/text", "/api/jobs/model"],
    "scripts/blender_pipeline.py": ["--self-test", "bpy.ops.wm.obj_export"],
    "README.md": ["Phase 0.5", "Required File Changes", "Stable Fast 3D", "70%"],
}


def main() -> int:
    spec = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("README.md")
    if not spec.exists():
        print(f"missing spec: {spec}")
        return 1
    failed = False
    for filename in REQUIRED_FILES:
        path = Path(filename)
        if not path.exists():
            print(f"missing file: {filename}")
            failed = True
    for filename, symbols in REQUIRED_SYMBOLS.items():
        path = Path(filename)
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for symbol in symbols:
            if symbol not in text:
                print(f"missing symbol: {symbol} in {filename}")
                failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

