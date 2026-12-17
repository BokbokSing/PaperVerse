from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from src.lowpoly_paper.vsa_layer_a.mesh_io import load_and_admit_glb, sha256_path
from src.lowpoly_paper.vsa_layer_a.pipeline import LayerAConfig, run
from src.lowpoly_paper.vsa_review import VIEW_NAMES, contact_sheet, write_checklist


def _source(root: Path) -> Path:
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    path = root / "source.glb"
    path.write_bytes(mesh.export(file_type="glb"))
    return path


def test_checksum_mismatch_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_and_admit_glb(_source(tmp_path), expected_sha256="0" * 64)


def test_orientation_contradiction_fails_closed(tmp_path: Path) -> None:
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    faces = np.asarray(mesh.faces).copy()
    faces[0] = faces[0, ::-1]
    source = tmp_path / "reversed_face.glb"
    source.write_bytes(
        trimesh.Trimesh(mesh.vertices, faces, process=False).export(file_type="glb")
    )
    with pytest.raises(ValueError, match="closed oriented mesh"):
        load_and_admit_glb(source)


def test_human_review_contact_sheet_and_checklist(tmp_path: Path) -> None:
    review = tmp_path / "human_review"
    for side, color in (("input", (120, 140, 160)), ("output", (230, 120, 40))):
        destination = review / "views" / side
        destination.mkdir(parents=True)
        for view_name in VIEW_NAMES:
            Image.new("RGB", (8, 8), color).save(destination / f"{view_name}.png")
    sheet = contact_sheet(review)
    checklist = write_checklist(review)
    with Image.open(sheet) as rendered:
        assert rendered.size == (2048, 2184)
    assert "visual recognizability remains unverified" in checklist.read_text()


def test_synthetic_glb_run_is_deterministic_and_writes_glb(tmp_path: Path) -> None:
    source = _source(tmp_path)
    source_sha = sha256_path(source)
    config = LayerAConfig(
        budgets=(8,),
        thresholds=(0.6,),
        switch_sweeps=20,
        maximum_self_intersection_pairs=0,
        extremal_refinement_enabled=False,
    )
    progress: list[dict] = []
    first = run(
        source, tmp_path / "first", expected_source_sha256=source_sha, config=config,
        progress_callback=progress.append,
    )
    second = run(source, tmp_path / "second", expected_source_sha256=source_sha, config=config)

    assert first["stage_gate"]["status"] == "passed"
    assert second["stage_gate"]["status"] == "passed"
    np.testing.assert_array_equal(
        np.load(tmp_path / "first/l21_8p/face_to_region.npy"),
        np.load(tmp_path / "second/l21_8p/face_to_region.npy"),
    )
    first_glb = tmp_path / "first/selected/repaired_triangles.glb"
    second_glb = tmp_path / "second/selected/repaired_triangles.glb"
    assert first_glb.is_file()
    assert sha256_path(first_glb) == sha256_path(second_glb)
    admitted, receipt = load_and_admit_glb(first_glb)
    assert len(admitted.faces) > 0
    assert receipt["topology"]["closed_two_manifold"] is True
    assert [item["stage"] for item in progress] == [
        "vsa_budget", "vsa_budget", "vsa_selection",
    ]
    assert progress[-1]["progress"] == 0.82
