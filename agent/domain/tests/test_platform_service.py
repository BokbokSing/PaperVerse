from __future__ import annotations

from pathlib import Path

from src.lowpoly_paper.platform.config import PlatformSettings
from src.lowpoly_paper.platform.job_store import JobStore
from src.lowpoly_paper.platform.service import ToolService


DOMAIN_ROOT = Path(__file__).resolve().parents[1]
AGENT_ROOT = DOMAIN_ROOT.parent
PROJECT_ROOT = AGENT_ROOT.parent


def _settings(tmp_path: Path, profile: str = "mac_local") -> PlatformSettings:
    return PlatformSettings(
        profile=profile,
        project_root=tmp_path,
        catalog_path=AGENT_ROOT / "platform/contracts/tool_catalog.v1.json",
        state_root=tmp_path / "state",
        artifact_root=tmp_path / "artifacts",
        allowed_input_roots=(PROJECT_ROOT, tmp_path),
    )


def _request(key: str = "same") -> dict:
    return {"schema_version": "1.0", "tool": "system.preflight", "tool_version": "1.0.0", "client_request_id": "test", "idempotency_key": key, "inputs": {}, "parameters": {}}


def test_async_preflight_and_idempotency(tmp_path: Path) -> None:
    service = ToolService(_settings(tmp_path))
    try:
        first = service.submit(_request())
        second = service.submit(_request())
        assert first["job_id"] == second["job_id"]
        terminal = service.wait(first["job_id"], timeout=5)
        assert terminal["status"] == "succeeded"
        assert terminal["artifacts"]
    finally:
        service.close()


def test_unavailable_profile_finishes_with_diagnostic(tmp_path: Path) -> None:
    service = ToolService(_settings(tmp_path, profile="dgx_cuda"))
    try:
        terminal = service.wait(service.submit(_request("dgx"))["job_id"], timeout=5)
        assert terminal["status"] == "failed"
        assert terminal["error"]["code"] == "tool_unavailable"
        assert terminal["artifacts"] == []
    finally:
        service.close()


def test_undeclared_parameters_are_rejected(tmp_path: Path) -> None:
    service = ToolService(_settings(tmp_path))
    try:
        request = _request("invalid-parameter")
        request["parameters"] = {"shell_command": "rm -rf /"}
        try:
            service.submit(request)
        except Exception as exc:
            assert "unknown tool parameters" in str(exc)
        else:
            raise AssertionError("undeclared parameter was accepted")
    finally:
        service.close()


def test_idempotency_key_rejects_different_request(tmp_path: Path) -> None:
    service = ToolService(_settings(tmp_path))
    try:
        service.submit(_request("conflict"))
        changed = _request("conflict")
        changed["client_request_id"] = "different"
        try:
            service.submit(changed)
        except Exception as exc:
            assert "different request" in str(exc)
        else:
            raise AssertionError("idempotency conflict was accepted")
    finally:
        service.close()


def test_list_jobs_filters_by_run_scoped_client_request_prefix(tmp_path: Path) -> None:
    service = ToolService(_settings(tmp_path))
    try:
        first = _request("run-one")
        first["client_request_id"] = "run_one:texture:1"
        second = _request("run-two")
        second["client_request_id"] = "run_two:texture:1"
        first_job = service.submit(first)
        service.submit(second)
        payload = service.list_run_jobs("run_one")
        assert payload["count"] == 1
        assert payload["run_id"] == "run_one"
        assert payload["jobs"][0]["job_id"] == first_job["job_id"]
    finally:
        service.close()


def test_store_recovers_interrupted_job(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = JobStore(settings.state_root)
    job = {
        "schema_version": "1.0", "job_id": "interrupted", "tool": "x", "tool_version": "1", "profile": "mac_local",
        "status": "running", "created_at": "2026-01-01T00:00:00+00:00", "started_at": None, "updated_at": "2026-01-01T00:00:00+00:00",
        "finished_at": None, "progress": 0.5, "diagnostics": [], "provenance": {}, "artifacts": [], "error": None, "remote_job_id": None,
    }
    store.save(job)
    recovered = JobStore(settings.state_root).get("interrupted")
    assert recovered["status"] == "failed"
    assert recovered["error"]["code"] == "gateway_restarted"


def test_remote_orchestrator_capability_is_merged_before_agent_selection(tmp_path: Path) -> None:
    class RemoteBackend:
        def capabilities(self):
            return {
                "schema_version": "1.0",
                "profile": "mac_local",
                "tools": [
                    {"name": "system.preflight", "version": "1.0.0", "available": True, "diagnostics": []},
                    {
                        "name": "shape.hunyuan3d_2mv",
                        "version": "1.0.0",
                        "available": False,
                        "diagnostics": ["provider URL is not configured: hunyuan_shape"],
                        "provider_id": "hunyuan_shape",
                    },
                ],
            }

        def execute(self, request, cancel_event):
            raise AssertionError("capability test must not execute a job")

    settings = _settings(tmp_path)
    settings = PlatformSettings(**{
        **settings.__dict__,
        "orchestrator_base_url": "http://127.0.0.1:8791",
        "orchestrator_token": "fixture-token",
    })
    service = ToolService(settings, backend=RemoteBackend())
    try:
        capabilities = {item["name"]: item for item in service.capabilities()["tools"]}
        assert capabilities["system.preflight"]["available"] is True
        assert capabilities["shape.hunyuan3d_2mv"]["available"] is False
        assert capabilities["shape.hunyuan3d_2mv"]["provider_id"] == "hunyuan_shape"
        assert "provider URL" in capabilities["shape.hunyuan3d_2mv"]["diagnostics"][0]
        assert capabilities["segment.p3sam"]["available"] is False
        assert "does not expose" in capabilities["segment.p3sam"]["diagnostics"][0]
    finally:
        service.close()


def test_remote_orchestrator_version_mismatch_blocks_agent_selection(tmp_path: Path) -> None:
    class RemoteBackend:
        def capabilities(self):
            return {
                "schema_version": "1.0",
                "profile": "mac_local",
                "tools": [{"name": "system.preflight", "version": "2.0.0", "available": True, "diagnostics": []}],
            }

        def execute(self, request, cancel_event):
            raise AssertionError("capability test must not execute a job")

    service = ToolService(_settings(tmp_path), backend=RemoteBackend())
    try:
        capabilities = {item["name"]: item for item in service.capabilities()["tools"]}
        assert capabilities["system.preflight"]["available"] is False
        assert "version mismatch" in capabilities["system.preflight"]["diagnostics"][0]
    finally:
        service.close()
