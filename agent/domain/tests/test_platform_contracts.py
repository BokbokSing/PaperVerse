from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.lowpoly_paper.platform.contracts import ContractError, artifact_ref, validate_job_request


DOMAIN_ROOT = Path(__file__).resolve().parents[1]
AGENT_ROOT = DOMAIN_ROOT.parent


def test_contract_schema_files_are_versioned_json() -> None:
    for name in ("artifact_ref.v1.json", "tool_job_request.v1.json", "tool_job.v1.json", "provider_registry.v1.json"):
        payload = json.loads((AGENT_ROOT / "platform" / "contracts" / "schemas" / name).read_text(encoding="utf-8"))
        assert payload["$schema"].endswith("2020-12/schema")
        assert payload["type"] == "object"


def test_request_validation_and_artifact_hash(tmp_path: Path) -> None:
    request = {
        "schema_version": "1.0",
        "tool": "system.preflight",
        "tool_version": "1.0.0",
        "client_request_id": "test-1",
        "inputs": {},
        "parameters": {},
    }
    assert validate_job_request(request) is request
    path = tmp_path / "result.txt"
    path.write_text("real output", encoding="utf-8")
    ref = artifact_ref(path, artifact_id="a1", kind="report", producer={"tool": "test", "tool_version": "1", "job_id": "j1", "profile": "mac_local"})
    assert ref["size_bytes"] == 11
    assert len(ref["sha256"]) == 64
    assert ref["uri"].startswith("file:")


def test_request_rejects_wrong_schema() -> None:
    with pytest.raises(ContractError, match="unsupported schema_version"):
        validate_job_request({"schema_version": "2", "tool": "x", "tool_version": "1", "client_request_id": "x", "inputs": {}, "parameters": {}})
