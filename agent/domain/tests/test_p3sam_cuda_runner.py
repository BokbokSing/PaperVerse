from __future__ import annotations

import importlib.util
from pathlib import Path

import trimesh


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_p3sam_cuda.py"


def _module():
    spec = importlib.util.spec_from_file_location("run_p3sam_cuda", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_mesh_loader_preserves_duplicate_and_degenerate_faces(tmp_path: Path) -> None:
    mesh_path = tmp_path / "source.glb"
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        faces=[[0, 1, 2], [0, 1, 2], [0, 0, 1]],
        process=False,
    )
    mesh.export(mesh_path)

    loaded = _module()._load_source_mesh(mesh_path)

    assert len(loaded.faces) == 3
