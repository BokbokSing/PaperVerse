from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from scripts.run_abstract_plan_tool import main as run_abstract_plan
from scripts.run_abstract_mesh_tool import main as run_abstract_mesh
from src.lowpoly_paper.abstract_backends import _export_glb
from src.lowpoly_paper.abstract_plan import AbstractPlanError, write_abstract_plan
from src.lowpoly_paper.mesh import write_obj
from src.lowpoly_paper.primitive_generators import make_box, make_profiled_oval_polyhedron
from src.lowpoly_paper.primitives import AbstractMeshEvidenceError, write_abstract_mesh


def _source_mesh(tmp_path: Path) -> Path:
    path = tmp_path / "source.obj"
    write_obj(make_box((0.0, 0.0, 0.0), 2.0, 1.5, 1.0), path)
    return path


def _segments(tmp_path: Path, parts: list[dict], quality: dict) -> Path:
    path = tmp_path / "part_segments.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "stage": "part_segments",
                "algorithm": "test_face_sets",
                "face_count": 12,
                "parts": parts,
                "quality": quality,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_single_segment_quality_failure_still_produces_diagnostic_chain(tmp_path: Path) -> None:
    source = _source_mesh(tmp_path)
    segments = _segments(
        tmp_path,
        [{"part_id": "p3sam_000", "semantic_label": "unknown", "face_ids": list(range(12))}],
        {
            "status": "failed_quality_gate",
            "part_count": 1,
            "can_claim_part_aware_mesh_segments": False,
            "can_claim_semantic_part_segments": False,
        },
    )
    output = tmp_path / "output"

    assert run_abstract_plan(
        ["--source-mesh", str(source), "--part-segments", str(segments), "--output-dir", str(output)]
    ) == 0

    result = json.loads((output / "tool_result.json").read_text(encoding="utf-8"))
    graph = json.loads((output / "reports" / "primitive_graph_assembled.json").read_text(encoding="utf-8"))
    assert result["status"] == "succeeded_diagnostic"
    assert graph["mesh_to_abstract_evidence"]["status"] == "measured_mesh_abstraction_diagnostic"
    assert graph["mesh_to_abstract_evidence"]["can_claim_true_3d_abstraction"] is False
    assert graph["nodes"][0]["parameters"]["estimated_from"] == "mesh_part_face_set_diagnostic"

    abstract_path = output / "model" / "abstract_mesh.obj"
    report = write_abstract_mesh(source, abstract_path, output / "reports", graph)
    assert report["status"] == "succeeded_diagnostic"
    assert report["artifact_output_written"] is True
    assert report["product_output_written"] is False
    assert report["fabrication_ready"] is False
    assert abstract_path.stat().st_size > 0


def test_measured_multiple_face_sets_preserve_part_evidence(tmp_path: Path) -> None:
    source = _source_mesh(tmp_path)
    segments = _segments(
        tmp_path,
        [
            {"part_id": "body_faces", "semantic_label": "body", "face_ids": list(range(6))},
            {"part_id": "detail_faces", "semantic_label": "detail", "face_ids": list(range(6, 12))},
        ],
        {
            "status": "passed",
            "part_count": 2,
            "can_claim_part_aware_mesh_segments": True,
            "can_claim_semantic_part_segments": True,
        },
    )
    output = tmp_path / "output"

    report = write_abstract_plan(source, segments, output)

    semantic = json.loads((output / "reports" / "semantic_parts.json").read_text(encoding="utf-8"))
    assembled = json.loads((output / "reports" / "primitive_graph_assembled.json").read_text(encoding="utf-8"))
    assert report["status"] == "succeeded"
    assert report["part_segmentation_evidence"]["can_claim_part_aware_abstraction"] is True
    assert {part["source_segment_id"] for part in semantic["parts"]} == {"body_faces", "detail_faces"}
    assert all(part["segment_bbox"]["dimensions"] for part in semantic["parts"])
    assert assembled["assembly"]["status"] == "succeeded"


def test_glb_is_normalized_from_y_up_and_preserves_profiled_part_geometry(tmp_path: Path) -> None:
    pear = make_profiled_oval_polyhedron(
        (0.0, 0.0, 0.0),
        1.4,
        1.3,
        2.0,
        [
            {"z": -1.0, "rx": 0.0, "ry": 0.0},
            {"z": -0.75, "rx": 0.72, "ry": 0.72},
            {"z": -0.25, "rx": 1.0, "ry": 1.0},
            {"z": 0.25, "rx": 0.78, "ry": 0.78},
            {"z": 0.75, "rx": 0.38, "ry": 0.38},
            {"z": 1.0, "rx": 0.0, "ry": 0.0},
        ],
        12,
    )
    pear_mesh = trimesh.Trimesh(pear.vertices, pear.faces, process=False)
    stem_mesh = trimesh.creation.cylinder(radius=0.12, height=0.65, sections=10)
    stem_mesh.apply_translation((0.0, 0.0, 1.25))
    z_up = trimesh.util.concatenate([pear_mesh, stem_mesh])
    # Inverse of the production glTF normalization: (x, y, z) -> (x, z, -y).
    vertices = z_up.vertices.copy()
    z_up.vertices = np.column_stack((vertices[:, 0], vertices[:, 2], -vertices[:, 1]))
    source = tmp_path / "pear-y-up.glb"
    source.write_bytes(z_up.export(file_type="glb"))

    raw = trimesh.load(source, force="mesh", process=False)
    components = trimesh.graph.connected_components(raw.face_adjacency, nodes=np.arange(len(raw.faces)))
    components = sorted(([int(face_id) for face_id in component] for component in components), key=len, reverse=True)
    segments = tmp_path / "part_segments.json"
    segments.write_text(
        json.dumps(
            {
                "face_count": len(raw.faces),
                "parts": [
                    {"part_id": "body", "semantic_label": "unknown", "face_ids": components[0]},
                    {"part_id": "stem", "semantic_label": "unknown", "face_ids": components[1]},
                ],
                "quality": {"status": "passed", "part_count": 2, "can_claim_part_aware_mesh_segments": True},
            }
        ),
        encoding="utf-8",
    )

    output = tmp_path / "output"
    write_abstract_plan(source, segments, output)
    semantic = json.loads((output / "reports/semantic_parts.json").read_text(encoding="utf-8"))
    graph = json.loads((output / "reports/primitive_graph_assembled.json").read_text(encoding="utf-8"))
    body = next(part for part in semantic["parts"] if part["source_segment_id"] == "body")
    stem = next(part for part in semantic["parts"] if part["source_segment_id"] == "stem")
    assert graph["coordinate_normalization"]["source_coordinate_system"] == "gltf_y_up"
    assert stem["primitive"] == "cylinder"
    assert stem["segment_bbox"]["center"][2] > body["segment_bbox"]["center"][2]
    assert body["fit_overrides"]["radial_profile"][3]["rx"] > body["fit_overrides"]["radial_profile"][5]["rx"]


def test_profiled_oval_is_watertight_and_retains_asymmetric_silhouette() -> None:
    profile = [
        {"z": -1.0, "rx": 0.0, "ry": 0.0},
        {"z": -0.5, "rx": 1.0, "ry": 0.9},
        {"z": 0.0, "rx": 0.8, "ry": 0.75},
        {"z": 0.5, "rx": 0.35, "ry": 0.3},
        {"z": 1.0, "rx": 0.0, "ry": 0.0},
    ]
    generated = make_profiled_oval_polyhedron((0, 0, 0), 2.0, 2.0, 3.0, profile, 12)
    mesh = trimesh.Trimesh(generated.vertices, generated.faces, process=False)
    assert mesh.is_watertight
    lower_width = np.ptp(mesh.vertices[(mesh.vertices[:, 2] < -0.6) & (mesh.vertices[:, 2] > -0.9), 0])
    upper_width = np.ptp(mesh.vertices[(mesh.vertices[:, 2] > 0.6) & (mesh.vertices[:, 2] < 0.9), 0])
    assert lower_width > upper_width * 2


def test_invalid_face_ids_are_contract_failure(tmp_path: Path) -> None:
    source = _source_mesh(tmp_path)
    segments = _segments(
        tmp_path,
        [{"part_id": "bad", "semantic_label": "unknown", "face_ids": [99]}],
        {"status": "failed_quality_gate", "part_count": 1},
    )

    with pytest.raises(AbstractPlanError, match="invalid source face IDs"):
        write_abstract_plan(source, segments, tmp_path / "output")


def test_empty_primitive_graph_remains_execution_failure(tmp_path: Path) -> None:
    source = _source_mesh(tmp_path)
    output = tmp_path / "model" / "abstract_mesh.obj"
    reports = tmp_path / "reports"
    reports.mkdir()

    with pytest.raises(AbstractMeshEvidenceError, match="contains no nodes"):
        write_abstract_mesh(source, output, reports, {"nodes": []})
    assert not output.exists()


def test_abstract_build_exports_manufacturing_obj_and_browser_glb(tmp_path: Path) -> None:
    source = _source_mesh(tmp_path)
    segments = _segments(
        tmp_path,
        [{"part_id": "body", "semantic_label": "body", "face_ids": list(range(12))}],
        {
            "status": "failed_quality_gate",
            "part_count": 1,
            "can_claim_part_aware_mesh_segments": False,
            "can_claim_semantic_part_segments": False,
        },
    )
    plan_output = tmp_path / "plan"
    build_output = tmp_path / "build"

    assert run_abstract_plan(
        ["--source-mesh", str(source), "--part-segments", str(segments), "--output-dir", str(plan_output)]
    ) == 0
    assert run_abstract_mesh(
        [
            "--source-mesh",
            str(source),
            "--primitive-graph",
            str(plan_output / "reports" / "primitive_graph_assembled.json"),
            "--output-dir",
            str(build_output),
        ]
    ) == 0

    obj_path = build_output / "model" / "abstract_mesh.obj"
    glb_path = build_output / "model" / "abstract_mesh.glb"
    result = json.loads((build_output / "tool_result.json").read_text(encoding="utf-8"))
    assert obj_path.stat().st_size > 0
    assert glb_path.stat().st_size > 0
    assert result["status"] == "succeeded_diagnostic"
    assert result["artifacts"]["abstract_mesh"] == "model/abstract_mesh.obj"
    assert result["artifacts"]["abstract_mesh_glb"] == "model/abstract_mesh.glb"
    assert result["report"]["viewer_mesh"] == "model/abstract_mesh.glb"
    assert result["report"]["backend"] == "template"
    assert result["report"]["backend_selection"]["interchangeability"]["downstream_contract_unchanged"] is True
    assert result["report"]["backend_selection"]["interchangeability"]["viewer_coordinate_system"] == "gltf_y_up"


def test_browser_glb_rotates_internal_z_up_geometry_to_gltf_y_up(tmp_path: Path) -> None:
    obj_path = tmp_path / "asymmetric.obj"
    glb_path = tmp_path / "asymmetric.glb"
    write_obj(make_box((0.0, 0.0, 0.0), 2.0, 3.0, 5.0), obj_path)

    _export_glb(obj_path, glb_path)

    manufacturing = trimesh.load(obj_path, force="mesh", process=False)
    viewer = trimesh.load(glb_path, force="mesh", process=False)
    assert np.allclose(manufacturing.extents, [2.0, 3.0, 5.0])
    assert np.allclose(viewer.extents, [2.0, 5.0, 3.0])


def test_vsa_backend_exports_the_same_canonical_artifact_contract(tmp_path: Path) -> None:
    source = tmp_path / "source.glb"
    source.write_bytes(trimesh.creation.icosphere(subdivisions=1, radius=1.0).export(file_type="glb"))
    output = tmp_path / "vsa-build"

    assert run_abstract_mesh(
        [
            "--source-mesh",
            str(source),
            "--output-dir",
            str(output),
            "--backend",
            "vsa_layer_a",
            "--fallback-backend",
            "none",
            "--vsa-budgets",
            "8",
            "--vsa-thresholds",
            "0.6",
            "--vsa-switch-sweeps",
            "20",
            "--vsa-maximum-self-intersection-pairs",
            "0",
            "--disable-vsa-extremal-refinement",
        ]
    ) == 0

    result = json.loads((output / "tool_result.json").read_text(encoding="utf-8"))
    selection = json.loads((output / "reports/abstract_backend_selection.json").read_text(encoding="utf-8"))
    assert (output / "model/abstract_mesh.obj").stat().st_size > 0
    assert (output / "model/abstract_mesh.glb").stat().st_size > 0
    assert result["artifacts"]["abstract_mesh"] == "model/abstract_mesh.obj"
    assert result["artifacts"]["abstract_mesh_glb"] == "model/abstract_mesh.glb"
    assert result["artifacts"]["vsa_review_contact_sheet"] == (
        "human_review/input_vs_layer_a_contact_sheet.png"
    )
    assert result["artifacts"]["vsa_review_gate"] == "human_review/manual_review.json"
    gate = json.loads((output / result["artifacts"]["vsa_review_gate"]).read_text(encoding="utf-8"))
    assert gate["status"] == "pending_human_review"
    assert gate["blocks_visual_recognizability_claim"] is True
    assert result["status"] == "succeeded_diagnostic"
    assert result["report"]["backend"] == "vsa_layer_a"
    assert selection["selected_backend"] == "vsa_layer_a"
    assert selection["interchangeability"]["downstream_contract_unchanged"] is True


def test_vsa_backend_normalizes_a_derived_copy_without_mutating_source(tmp_path: Path) -> None:
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    faces = list(mesh.faces) + [[0, 0, 1]]
    source = tmp_path / "source-with-degenerate-face.glb"
    source.write_bytes(trimesh.Trimesh(mesh.vertices, faces, process=False).export(file_type="glb"))
    source_before = source.read_bytes()
    output = tmp_path / "normalized-vsa-build"

    assert run_abstract_mesh(
        [
            "--source-mesh", str(source),
            "--output-dir", str(output),
            "--backend", "vsa_layer_a",
            "--fallback-backend", "none",
            "--vsa-budgets", "8",
            "--vsa-thresholds", "0.6",
            "--vsa-maximum-self-intersection-pairs", "0",
            "--disable-vsa-extremal-refinement",
        ]
    ) == 0

    result = json.loads((output / "tool_result.json").read_text(encoding="utf-8"))
    normalization = result["report"]["source_normalization"]
    assert source.read_bytes() == source_before
    assert normalization["status"] == "normalized_derived_copy"
    assert normalization["removed_degenerate_face_count"] == 1
    assert normalization["strict_admission"]["oriented_two_manifold"] is True
