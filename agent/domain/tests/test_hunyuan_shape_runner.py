from __future__ import annotations

from pathlib import Path

import pytest

from scripts.run_hunyuan3d_2mv_shape import (
    _generated_mesh_is_usable,
    _mesh_topology_stats,
    _shape_exit_code,
    _validate_input_gate,
    resolve_hunyuan_model_reference,
    validate_hunyuan_model_reference,
)


class _Mesh:
    vertices = [(0.0, 0.0, 0.0)]
    faces = [(0, 0, 0)]


def test_model_defaults_to_declared_project_root(tmp_path: Path) -> None:
    result = resolve_hunyuan_model_reference(None, project_root=tmp_path, environ={})

    assert result["kind"] == "local"
    assert result["source"] == "project_default"
    assert result["reference"] == str(
        (tmp_path / "vendor/hunyuan3d_models/Hunyuan3D-2mv").resolve()
    )


def test_model_environment_override_is_resolved_from_project_root(tmp_path: Path) -> None:
    result = resolve_hunyuan_model_reference(
        None,
        project_root=tmp_path,
        environ={"LOWPOLY_HUNYUAN_SHAPE_MODEL": "models/hunyuan"},
    )

    assert result["kind"] == "local"
    assert result["source"] == "environment"
    assert result["reference"] == str((tmp_path / "models/hunyuan").resolve())


def test_complete_local_model_passes_without_network(tmp_path: Path) -> None:
    model_dir = tmp_path / "hunyuan3d-dit-v2-mv-turbo"
    model_dir.mkdir()
    (model_dir / "config.yaml").write_text("model: fixture\n", encoding="utf-8")
    (model_dir / "model.fp16.safetensors").write_bytes(b"local-weight-proof")

    result = validate_hunyuan_model_reference(
        {"kind": "local", "reference": str(tmp_path)},
        subfolder="hunyuan3d-dit-v2-mv-turbo",
        variant="fp16",
        allow_remote_download=False,
    )

    assert result["status"] == "local_model_complete"
    assert result["weight"].endswith("model.fp16.safetensors")


def test_incomplete_local_model_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="local Hunyuan Shape model is incomplete"):
        validate_hunyuan_model_reference(
            {"kind": "local", "reference": str(tmp_path)},
            subfolder="hunyuan3d-dit-v2-mv-turbo",
            variant="fp16",
            allow_remote_download=False,
        )


def test_remote_model_requires_explicit_download_permission() -> None:
    with pytest.raises(RuntimeError, match="remote Hunyuan model download is disabled"):
        validate_hunyuan_model_reference(
            {"kind": "huggingface_hub", "reference": "tencent/Hunyuan3D-2mv"},
            subfolder="hunyuan3d-dit-v2-mv-turbo",
            variant="fp16",
            allow_remote_download=False,
        )


def test_failed_input_quality_gate_stops_shape_generation(tmp_path: Path) -> None:
    gate_path = tmp_path / "hunyuan_input_quality_gate.json"
    gate_path.write_text(
        '{"status":"failed","claims":{"can_claim_three_clean_hunyuan_inputs":false},'
        '"hard_failures":["left:canonical_subject_scale_inconsistent"]}',
        encoding="utf-8",
    )

    result = _validate_input_gate({
        "capture_evidence": {"hunyuan_input_quality_gate": str(gate_path)},
    })

    assert result["status"] == "failed"
    assert result["execution_disposition"] == "stop"
    assert result["claim_level"] == "diagnostic"
    assert result["hard_failures"] == ["left:canonical_subject_scale_inconsistent"]


def test_missing_input_quality_report_remains_runtime_failure(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Hunyuan input quality gate missing"):
        _validate_input_gate({
            "capture_evidence": {"hunyuan_input_quality_gate": str(tmp_path / "missing.json")},
        })


def test_real_mesh_artifact_is_usable_independent_of_quality_score(tmp_path: Path) -> None:
    output = tmp_path / "diagnostic.glb"
    output.write_bytes(b"real-generated-glb")

    assert _generated_mesh_is_usable(_Mesh(), output) is True


def test_missing_or_empty_mesh_artifact_remains_execution_failure(tmp_path: Path) -> None:
    output = tmp_path / "empty.glb"
    output.write_bytes(b"")

    assert _generated_mesh_is_usable(_Mesh(), output) is False


def test_semantically_unresolved_component_proceeds_to_segmentation() -> None:
    assert _shape_exit_code(
        generated_mesh_usable=True,
        topology_passed=True,
        can_segment=True,
    ) == 0


def test_shape_still_fails_when_segmentation_is_not_safe() -> None:
    assert _shape_exit_code(
        generated_mesh_usable=True,
        topology_passed=True,
        can_segment=False,
    ) == 2


def test_near_surface_single_face_degenerates_do_not_block_valid_main_mesh() -> None:
    import numpy as np
    import trimesh

    main = trimesh.creation.icosphere(subdivisions=4)
    extra_vertices = np.asarray(main.vertices[:3]).copy()
    combined = trimesh.util.concatenate([
        main,
        trimesh.Trimesh(vertices=extra_vertices, faces=[[0, 1, 2]], process=False),
    ])

    result = _mesh_topology_stats(combined)

    assert result["status"] == "passed"
    assert result["connected_component_count"] == 2
    assert result["requires_semantic_component_resolution"] is False
    assert result["claims"]["can_proceed_to_texture_or_abstract_mesh"] is True
    assert result["component_evidence"][1]["classification"] == "near_surface_degenerate_fragment"
