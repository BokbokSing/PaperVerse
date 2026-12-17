from __future__ import annotations

import json
import zipfile

from lowpoly_paper.assembly_manual import write_assembly_plan
from lowpoly_paper.connectors import write_connector_plan
from lowpoly_paper.cut_plan import write_cut_plan
from scripts.run_product_package_tool import build_product_package


def _fixture_graph() -> dict:
    return {
        "nodes": [
            {"part_id": "body", "primitive": "box", "parameters": {"unfold_template": "box_cross"}},
            {"part_id": "top", "primitive": "box", "parameters": {"unfold_template": "box_cross"}},
        ]
    }


def _fixture_recipe() -> dict:
    return {
        "id": "fixture",
        "parts": [{"id": "body"}, {"id": "top"}],
        "manual_order": ["body", "top"],
        "connectors": [
            {"id": "joint", "type": "glue_tab", "from_part": "body", "to_part": "top", "order": 1}
        ],
        "quality": {"status": "development", "hard_failures": [], "fabrication_ready": False},
    }


def test_fabrication_parameters_change_real_domain_artifacts(tmp_path) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    connector = write_connector_plan(
        _fixture_recipe(), reports, _fixture_graph(),
        joint_type_policy="tab_slot_lock", assembly_clearance_mm=0.7,
    )
    assert connector["connectors"][0]["type"] == "tab_slot_lock"
    assert connector["connectors"][0]["binding"]["clearance_mm"] == 0.7

    cut_plan = write_cut_plan(
        _fixture_recipe(), connector, reports, _fixture_graph(),
        glue_tab_width_mm=8.5, tab_side="inside",
    )
    assert cut_plan["tabs"][0]["width_mm"] == 8.5
    assert cut_plan["tabs"][0]["side"] == "inside"

    manual = write_assembly_plan(
        _fixture_recipe(), connector, cut_plan, reports,
        instruction_granularity="detailed",
    )
    assert manual["parameters"]["instruction_granularity"] == "detailed"
    assert any(step["action"] == "verify_joint_alignment" for step in manual["steps"])


def test_deliverable_profile_filters_package_contents(tmp_path) -> None:
    layout = tmp_path / "layout.pdf"
    debug = tmp_path / "debug.json"
    layout.write_bytes(b"real-layout")
    debug.write_text(json.dumps({"debug": True}), encoding="utf-8")

    result = build_product_package(
        object_id="fixture", artifact_paths=[layout, debug], output_dir=tmp_path / "out",
        deliverable_profile="core",
    )
    assert result["deliverable_profile"] == "core"
    with zipfile.ZipFile(result["outputs"]["package"]) as archive:
        members = archive.namelist()
    assert any("layout" in member for member in members)
    assert not any("debug" in member for member in members)
