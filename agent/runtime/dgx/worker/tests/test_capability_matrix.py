from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[5]
SCRIPT = PROJECT_ROOT / "agent/scripts/verify_capability_matrix.py"


def _module():
    spec = importlib.util.spec_from_file_location("lowpoly_capability_matrix", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_complete_available_capability_matrix_has_no_missing_tools() -> None:
    report = _module().verify_static(PROJECT_ROOT)
    assert report["status"] == "passed", report["issues"]
    assert report["tool_count"] == 22
    assert report["provider_tool_count"] == 9
    expected = {
        "system.preflight", "artifact.inspect", "media.prepare_views", "media.prepare_text_views",
            "shape.hunyuan3d_2mv", "segment.p3sam", "texture.hunyuan3d_paint",
            "segment.partfield", "abstract.partfield_mc",
            "image.cross_view_cartoon_five", "architecture.house_analyze",
            "papercraft.house_compile", "quality.house_review",
        "papercraft.pipeline", "abstract.plan", "abstract.build", "connector.solve",
        "papercraft.cutplan", "papercraft.unfold", "manual.compile", "quality.review", "product.package",
    }
    assert {item["name"] for item in report["tools"]} == expected
    expected_profiles = {"dgx_cuda"}
    if (PROJECT_ROOT / "agent/runtime/mac/tool_bindings.mps.v1.json").is_file():
        expected_profiles.add("mac_local")
    for item in report["tools"]:
        assert set(item["profiles"]) == expected_profiles
        assert all(profile["binding_kind"] for profile in item["profiles"].values())


def test_missing_orchestrator_binding_fails_matrix(tmp_path: Path) -> None:
    module = _module()
    source_path = PROJECT_ROOT / "agent/runtime/mac/tool_bindings.mps.v1.json"
    if not source_path.is_file():
        pytest.skip("Mac profile is intentionally excluded from dgx-full")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    source["tools"] = [item for item in source["tools"] if item["name"] != "quality.review"]
    bindings = tmp_path / "bindings.json"
    bindings.write_text(json.dumps(source), encoding="utf-8")
    report = module.verify_static(PROJECT_ROOT, profiles={
        "mac_local": {
            "bindings": bindings,
            "registry": PROJECT_ROOT / "agent/runtime/mac/provider_registry.mps.v1.json",
            "provider_bindings": PROJECT_ROOT / "agent/runtime/mac/provider_bindings",
        }
    })
    assert report["status"] == "failed"
    assert any(item["code"] == "orchestrator_binding_missing" and item["detail"] == "quality.review" for item in report["issues"])


def test_provider_version_mismatch_fails_matrix(tmp_path: Path) -> None:
    module = _module()
    registry_source = PROJECT_ROOT / "agent/runtime/mac/provider_registry.mps.v1.json"
    if not registry_source.is_file():
        pytest.skip("Mac profile is intentionally excluded from dgx-full")
    registry = json.loads(registry_source.read_text(encoding="utf-8"))
    registry["providers"][0]["tools"][0]["version"] = "9.9.9"
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    report = module.verify_static(PROJECT_ROOT, profiles={
        "mac_local": {
            "bindings": PROJECT_ROOT / "agent/runtime/mac/tool_bindings.mps.v1.json",
            "registry": registry_path,
            "provider_bindings": PROJECT_ROOT / "agent/runtime/mac/provider_bindings",
        }
    })
    assert report["status"] == "failed"
    assert any(item["code"] == "provider_registry_version_mismatch" for item in report["issues"])
