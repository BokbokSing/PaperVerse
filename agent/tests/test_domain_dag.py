from __future__ import annotations

import pytest

from lowpoly_agent.domain_dag import DomainDagInputError, node_inputs, tool_order


def _artifact(tool: str, name: str) -> dict:
    return {"name": name, "uri": f"http://gateway/{name}", "producer": {"tool": tool}}


def test_tool_order_is_deterministic_and_packages_last() -> None:
    tools = tool_order("text")
    assert tools[:3] == ("media.prepare_text_views", "shape.hunyuan3d_2mv", "segment.p3sam")
    assert tools[-2:] == ("quality.review", "product.package")


def test_node_inputs_use_exact_upstream_artifact_uris() -> None:
    artifacts = [
        _artifact("media.prepare_text_views", "hunyuan_mv_input_manifest.json"),
        _artifact("shape.hunyuan3d_2mv", "model/hunyuan3d_2mv_shape.glb"),
        _artifact("segment.p3sam", "part_segments.json"),
        _artifact("abstract.plan", "reports/recipe.json"),
        _artifact("abstract.plan", "reports/primitive_graph_assembled.json"),
        _artifact("abstract.plan", "reports/semantic_parts.json"),
        _artifact("abstract.build", "model/abstract_mesh.obj"),
        _artifact("abstract.build", "model/abstract_mesh.glb"),
        _artifact("connector.solve", "reports/connector_plan.json"),
        _artifact("papercraft.cutplan", "reports/cut_plan.json"),
    ]
    shape = node_inputs("shape.hunyuan3d_2mv", run_id="run_real", prompt="apple", source_paths=[], artifacts=artifacts)
    plan = node_inputs("abstract.plan", run_id="run_real", prompt="apple", source_paths=[], artifacts=artifacts)
    quality = node_inputs("quality.review", run_id="run_real", prompt="apple", source_paths=[], artifacts=artifacts)
    texture = node_inputs("texture.hunyuan3d_paint", run_id="run_real", prompt="apple", source_paths=[], artifacts=artifacts)

    assert shape["manifest"] == "http://gateway/hunyuan_mv_input_manifest.json"
    assert plan["source_mesh"].endswith("hunyuan3d_2mv_shape.glb")
    assert plan["part_segments"].endswith("part_segments.json")
    assert quality["abstract_mesh"].endswith("abstract_mesh.obj")
    assert quality["primitive_graph"].endswith("primitive_graph_assembled.json")
    assert texture["input_glb"].endswith("abstract_mesh.glb")


def test_missing_dependency_fails_before_job_submission() -> None:
    with pytest.raises(DomainDagInputError, match="required artifact"):
        node_inputs("segment.p3sam", run_id="run_real", prompt="apple", source_paths=[], artifacts=[])


def test_package_excludes_logs_internal_results_empty_and_superseded_artifacts() -> None:
    artifacts = [
        _artifact("abstract.build", "model/abstract_mesh.obj"),
        {**_artifact("quality.review", "command.log"), "kind": "log", "size_bytes": 0},
        _artifact("quality.review", "tool_result.json"),
        {**_artifact("quality.review", "old_quality_report.json"), "superseded_by_job_id": "job_new"},
        {**_artifact("quality.review", "empty_report.json"), "size_bytes": 0},
        {**_artifact("quality.review", "quality_report.json"), "size_bytes": 123},
    ]

    inputs = node_inputs(
        "product.package",
        run_id="run_real",
        prompt="apple",
        source_paths=[],
        artifacts=artifacts,
    )

    assert inputs == {
        "object_id": "run_real",
        "artifacts": [
            "http://gateway/model/abstract_mesh.obj",
            "http://gateway/quality_report.json",
        ],
    }


def test_dependency_lookup_ignores_superseded_artifact() -> None:
    artifacts = [
        _artifact("shape.hunyuan3d_2mv", "current.glb"),
        {**_artifact("shape.hunyuan3d_2mv", "stale.glb"), "superseded_by_job_id": "job_current"},
    ]

    inputs = node_inputs(
        "segment.p3sam",
        run_id="run_real",
        prompt="apple",
        source_paths=[],
        artifacts=artifacts,
    )

    assert inputs["mesh"] == "http://gateway/current.glb"
