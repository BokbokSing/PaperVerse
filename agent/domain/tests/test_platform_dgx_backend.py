from __future__ import annotations

import threading
from pathlib import Path

from src.lowpoly_paper.platform.backends.base import ExecutionRequest
from src.lowpoly_paper.platform.backends.dgx_http import DgxHttpBackend
from src.lowpoly_paper.platform.catalog import ToolCatalog
from src.lowpoly_paper.platform.config import PlatformSettings


DOMAIN_ROOT = Path(__file__).resolve().parents[1]
AGENT_ROOT = DOMAIN_ROOT.parent
PROJECT_ROOT = AGENT_ROOT.parent


def test_dgx_submit_poll_and_artifact_mapping(tmp_path: Path) -> None:
    settings = PlatformSettings(
        profile="dgx_cuda",
        project_root=PROJECT_ROOT,
        catalog_path=AGENT_ROOT / "platform/contracts/tool_catalog.v1.json",
        state_root=tmp_path / "state",
        artifact_root=tmp_path / "artifacts",
        allowed_input_roots=(PROJECT_ROOT,),
        dgx_base_url="http://dgx.internal",
        dgx_token="secret",
        dgx_poll_seconds=0.01,
    )
    calls = []

    def transport(method, url, payload, headers, timeout):
        calls.append((method, url, headers.get("Authorization")))
        if method == "POST":
            return {"job_id": "remote-1", "status": "running"}
        return {"job_id": "remote-1", "status": "succeeded", "artifacts": [{"artifact_id": "remote:a", "uri": "s3://bucket/a.glb"}], "provenance": {"gpu": "spark"}}

    catalog = ToolCatalog(settings)
    request = {"schema_version": "1.0", "tool": "system.preflight", "tool_version": "1.0.0", "client_request_id": "x", "inputs": {}, "parameters": {}}
    progress = []
    result = DgxHttpBackend(settings, transport).execute(
        ExecutionRequest(
            "local-1",
            catalog.get("system.preflight"),
            request,
            tmp_path / "out",
            progress_callback=progress.append,
        ),
        threading.Event(),
    )
    assert result.status == "succeeded"
    assert result.remote_job_id == "remote-1"
    assert result.artifacts[0]["uri"].startswith("s3://")
    assert calls[0][2] == "Bearer secret"
    assert [item["status"] for item in progress] == ["running", "succeeded"]
