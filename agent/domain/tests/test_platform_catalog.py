from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.lowpoly_paper.platform.catalog import ToolCatalog
from src.lowpoly_paper.platform.config import PlatformSettings


DOMAIN_ROOT = Path(__file__).resolve().parents[1]
AGENT_ROOT = DOMAIN_ROOT.parent
PROJECT_ROOT = AGENT_ROOT.parent


def _settings(tmp_path: Path, profile: str, dgx_base: str = "", dgx_token: str = "") -> PlatformSettings:
    return PlatformSettings(
        profile=profile,
        project_root=PROJECT_ROOT,
        catalog_path=AGENT_ROOT / "platform/contracts/tool_catalog.v1.json",
        state_root=tmp_path / "state",
        artifact_root=tmp_path / "artifacts",
        allowed_input_roots=(PROJECT_ROOT, tmp_path),
        dgx_base_url=dgx_base,
        dgx_token=dgx_token,
    )


def test_catalog_names_are_stable_across_profiles(tmp_path: Path) -> None:
    mac = ToolCatalog(_settings(tmp_path / "mac", "mac_local"))
    dgx = ToolCatalog(_settings(tmp_path / "dgx", "dgx_cuda", "http://dgx.internal", "token"))
    assert [tool.name for tool in mac.all()] == [tool.name for tool in dgx.all()]
    assert mac.get("shape.hunyuan3d_2mv").version == "1.0.0"
    assert all(item["available"] for item in dgx.capabilities())
    mac_capabilities = {item["name"]: item for item in mac.capabilities()}
    assert mac_capabilities["segment.partfield"]["available"] is False
    assert "CUDA-only" in mac_capabilities["segment.partfield"]["diagnostics"][0]
    assert mac_capabilities["abstract.partfield_mc"]["available"] is False
    assert mac.get("abstract.plan").binding("mac_local")["executable"] == ".venv-sf3d/bin/python"
    assert dgx.get("abstract.plan").binding("dgx_cuda") == {"route": "/v1/jobs"}


def test_profile_template_rejects_unknown_and_cyclic_inheritance(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "mac_local")
    catalog_path = tmp_path / "catalog.json"
    tool = {
        "name": "fixture", "version": "1.0.0",
        "mac": {"extends": "missing"}, "dgx": {"route": "/v1/jobs"},
    }
    catalog_path.write_text(json.dumps({
        "schema_version": "1.0", "profile_templates": {}, "tools": [tool],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown profile template"):
        ToolCatalog(replace(settings, catalog_path=catalog_path))

    catalog_path.write_text(json.dumps({
        "schema_version": "1.0",
        "profile_templates": {"a": {"extends": "b"}, "b": {"extends": "a"}},
        "tools": [{**tool, "mac": {"extends": "a"}}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="profile template cycle"):
        ToolCatalog(replace(settings, catalog_path=catalog_path))


def test_unconfigured_dgx_is_diagnostic(tmp_path: Path) -> None:
    catalog = ToolCatalog(_settings(tmp_path, "dgx_cuda"))
    capability = catalog.capability(catalog.get("segment.p3sam"))
    assert capability["available"] is False
    assert "LOWPOLY_DGX_API_BASE" in capability["diagnostics"][0]


def test_catalog_capability_exposes_live_tool_schemas(tmp_path: Path) -> None:
    catalog = ToolCatalog(_settings(tmp_path, "mac_local"))
    capability = catalog.capability(catalog.get("media.prepare_views"))
    assert capability["input_schema"]["required"] == ["object_id", "paths"]
    assert capability["parameter_schema"]["properties"]["device"]["enum"] == ["auto", "cpu", "mps", "cuda"]
    text_capability = catalog.capability(catalog.get("media.prepare_text_views"))
    assert text_capability["input_schema"]["required"] == ["object_id", "prompt"]


def test_text_view_tool_reports_missing_generation_credential(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("EXTERNAL_IMAGE_API_TOKEN", raising=False)
    catalog = ToolCatalog(_settings(tmp_path, "mac_local"))

    unavailable = catalog.capability(catalog.get("media.prepare_text_views"))

    assert unavailable["available"] is False
    assert "EXTERNAL_IMAGE_API_TOKEN" in unavailable["diagnostics"][-1]
    monkeypatch.setenv("EXTERNAL_IMAGE_API_TOKEN", "configured")
    configured = catalog.capability(catalog.get("media.prepare_text_views"))
    assert not any("credential environment" in item for item in configured["diagnostics"])
