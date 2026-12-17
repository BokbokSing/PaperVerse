from __future__ import annotations

import json
import sys
import types
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from src.lowpoly_paper.house_v22_tools import (
    HouseV22Error,
    analyze_image,
    build_router_manifest,
    evaluate_bundle,
    make_bundle,
    safe_extract_bundle,
    stable_artifact_map,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_analyze_publishes_stable_tool_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = tmp_path / "house.png"
    Image.new("RGB", (40, 30), "white").save(image)
    strategy = types.SimpleNamespace(label="Gable House", method_family="box + pitched roof")
    fake_router = types.SimpleNamespace(
        STRATEGIES={"gable_house_v13": strategy},
        image_features=lambda _: {"width": 40, "height": 30, "aspect": 1.3333},
        route_case=lambda _row, _features: ("gable_house_v13", ["test route"], 0.9),
    )
    monkeypatch.setitem(sys.modules, "architecture_strategy_router", fake_router)

    report = analyze_image(image, tmp_path / "out", title="Test house")

    assert report["route"]["strategy_id"] == "gable_house_v13"
    result = json.loads((tmp_path / "out" / "tool_result.json").read_text(encoding="utf-8"))
    assert result["tool"] == "architecture.house_analyze"
    assert result["artifacts"] == {"analysis": "house_analysis.json"}


def test_compile_manifest_rejects_source_drift(tmp_path: Path) -> None:
    image = tmp_path / "house.png"
    image.write_bytes(b"current")
    analysis = {"source": {"sha256": "0" * 64}, "route": {"strategy_id": "gable_house_v13"}}
    with pytest.raises(HouseV22Error, match="source hash"):
        build_router_manifest(image, analysis, tmp_path / "manifest.json")


def test_bundle_quality_contract_passes(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    source.write_bytes(b"image")
    upstream = tmp_path / "upstream" / "house"
    upstream.mkdir(parents=True)
    (upstream / "v13_unified_assembly_instructions.pdf").write_bytes(b"%PDF-test")
    for name in ("v13_atomic_steps.json", "v13_sheet_to_step_manifest.json", "v13_part_inventory.json"):
        _write_json(upstream / name, {"schema_version": "1.0"})
    _write_json(upstream / "v13_interface_qa.json", {"status": "passed", "passes_contract": True})
    bundle = make_bundle(tmp_path / "upstream", tmp_path / "house_bundle.zip")

    report = evaluate_bundle(bundle, source, tmp_path / "quality")

    assert report["status"] == "passed"
    assert report["passes_70_target"] is True
    assert report["score"] == 100.0


def test_quality_reports_missing_contract_artifacts(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    source.write_bytes(b"image")
    bundle = tmp_path / "empty.zip"
    with zipfile.ZipFile(bundle, "w"):
        pass

    report = evaluate_bundle(bundle, source, tmp_path / "quality")

    assert report["status"] == "failed_quality_gate"
    assert "interface_qa" in report["missing_artifacts"]


def test_safe_extract_rejects_zip_slip(tmp_path: Path) -> None:
    bundle = tmp_path / "bad.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("../escaped.txt", "bad")
    with pytest.raises(HouseV22Error, match="unsafe archive member"):
        safe_extract_bundle(bundle, tmp_path / "extract")


def test_stable_artifact_map_uses_recursive_v13_outputs(tmp_path: Path) -> None:
    nested = tmp_path / "case" / "nested"
    nested.mkdir(parents=True)
    (nested / "v13_atomic_steps.json").write_text("{}", encoding="utf-8")
    (nested / "model.glb").write_bytes(b"glb")
    found = stable_artifact_map(tmp_path / "case")
    assert found["atomic_steps"] == nested / "v13_atomic_steps.json"
    assert found["model_glb"] == nested / "model.glb"
