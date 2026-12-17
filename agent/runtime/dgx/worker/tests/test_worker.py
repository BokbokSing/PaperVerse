from __future__ import annotations

import json
import time
import threading
from dataclasses import replace
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from lowpoly_dgx_worker.config import WorkerSettings
from lowpoly_dgx_worker.bindings import expand_argv
from lowpoly_dgx_worker.server import create_server
from lowpoly_dgx_worker.service import DgxWorkerService, _subprocess_failure


def _settings(tmp_path: Path, *, token: str = "") -> WorkerSettings:
    project = tmp_path / "project"
    project.mkdir()
    bindings = project / "bindings.json"
    bindings.write_text(json.dumps({
        "schema_version": "1.0",
        "profile": "dgx_cuda",
        "tools": [
            {"name": "system.preflight", "version": "1.0.0", "kind": "builtin"},
            {"name": "missing.model", "version": "1.0.0", "kind": "subprocess", "executable_default": "python3", "script": "missing.py", "required_paths": ["weights/model.bin"]},
        ],
    }), encoding="utf-8")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    return WorkerSettings(
        project_root=project,
        bindings_path=bindings,
        state_root=tmp_path / "state",
        artifact_root=tmp_path / "artifacts",
        allowed_input_roots=(inputs, tmp_path / "artifacts"),
        token=token,
        public_base_url="http://127.0.0.1:8791",
    )


def test_missing_real_tool_fails_without_fallback(tmp_path: Path) -> None:
    service = DgxWorkerService(_settings(tmp_path))
    try:
        submitted = service.submit({
            "schema_version": "1.0", "tool": "missing.model", "tool_version": "1.0.0",
            "client_request_id": "fixture", "idempotency_key": "fixture-1", "inputs": {}, "parameters": {},
        })
        terminal = service.wait(submitted["job_id"])
        assert terminal["status"] == "failed"
        assert terminal["error"]["code"] == "tool_unavailable"
        assert terminal["artifacts"] == []
    finally:
        service.close()


def test_subprocess_failure_marks_upstream_429_retryable(tmp_path: Path) -> None:
    output = tmp_path / "job"
    output.mkdir()
    (output / "command.log").write_text(
        'ApiError: Image edit API HTTP 429: {"code":"upstream_error","message":"上游负载已饱和"}',
        encoding="utf-8",
    )

    error = _subprocess_failure(output, 2)

    assert error == {
        "code": "upstream_temporarily_unavailable",
        "message": "An upstream provider is temporarily unavailable",
        "retryable": True,
        "details": {"log_artifact": "command.log", "exit_code": 2},
    }


def test_subprocess_reports_structured_incremental_progress(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    script = settings.project_root / "progress_tool.py"
    script.write_text(
        "import json, os, pathlib, time\n"
        "path = pathlib.Path(os.environ['LOWPOLY_PROGRESS_PATH'])\n"
        "path.write_text(json.dumps({'progress': 0.42, 'stage': 'mask', "
        "'message': 'foreground 2/3', 'completed': 2, 'total': 3}))\n"
        "time.sleep(0.5)\n",
        encoding="utf-8",
    )
    settings.bindings_path.write_text(json.dumps({
        "schema_version": "1.0",
        "profile": "dgx_cuda",
        "tools": [{
            "name": "fixture.progress", "version": "1.0.0", "kind": "subprocess",
            "executable_default": "python3", "script": "progress_tool.py",
        }],
    }), encoding="utf-8")
    service = DgxWorkerService(settings)
    try:
        submitted = service.submit({
            "schema_version": "1.0", "tool": "fixture.progress", "tool_version": "1.0.0",
            "client_request_id": "progress", "idempotency_key": "progress-1",
            "inputs": {}, "parameters": {},
        })
        observed = None
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            current = service.get(submitted["job_id"])
            if current and current.get("progress", 0) >= 0.42 and current["status"] == "running":
                observed = current
                break
            time.sleep(0.02)
        assert observed is not None
        assert observed["progress_detail"] == {
            "stage": "mask", "message": "foreground 2/3", "completed": 2, "total": 3,
        }
        assert service.wait(submitted["job_id"])["status"] == "succeeded"
    finally:
        service.close()


def test_binding_argv_expands_exact_composite_and_list_values() -> None:
    payload = {
        "inputs": {"paths": ["front.png", "back.png"]},
        "parameters": {},
        "_job_output_dir": "/srv/jobs/123",
    }
    binding = {
        "argv": [
            "--input", "${inputs.paths...}",
            "--device", "${parameters.device|cuda}",
            "--output", "${job.output_dir}/assets",
        ]
    }
    assert expand_argv(binding, payload) == [
        "--input", "front.png", "back.png",
        "--device", "cuda",
        "--output", "/srv/jobs/123/assets",
    ]


def test_binding_optional_argv_omits_flag_and_value_together() -> None:
    binding = {
        "argv": ["--image", "${inputs.image}"],
        "optional_argv": [
            {"flag": "--title", "value": "parameters.title"},
            {"flag": "--strategy-hint", "value": "parameters.strategy_hint"},
        ],
    }
    assert expand_argv(binding, {"inputs": {"image": "house.jpg"}, "parameters": {}}) == [
        "--image", "house.jpg",
    ]
    assert expand_argv(binding, {
        "inputs": {"image": "house.jpg"}, "parameters": {"title": "A-frame"},
    }) == ["--image", "house.jpg", "--title", "A-frame"]


def test_binding_argv_rejects_invalid_composite_placeholders() -> None:
    payload = {"inputs": {"paths": ["front.png"]}, "parameters": {}, "_job_output_dir": "/srv/job"}
    with pytest.raises(ValueError, match="missing composite argument value"):
        expand_argv({"argv": ["${parameters.missing}/output"]}, payload)
    with pytest.raises(ValueError, match="list expansion must occupy a complete argument"):
        expand_argv({"argv": ["prefix-${inputs.paths...}"]}, payload)
    with pytest.raises(ValueError, match="must be a scalar"):
        expand_argv({"argv": ["prefix-${inputs.paths}"]}, payload)


def test_binding_capability_requires_one_declared_credential_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = DgxWorkerService(_settings(tmp_path))
    try:
        binding = service.catalog.get("system.preflight")
        binding.raw["required_any_env"] = ["TOKEN_PRIMARY", "TOKEN_COMPAT"]
        monkeypatch.delenv("TOKEN_PRIMARY", raising=False)
        monkeypatch.delenv("TOKEN_COMPAT", raising=False)

        unavailable = service.catalog.capability(binding)
        assert unavailable["available"] is False
        assert "TOKEN_PRIMARY, TOKEN_COMPAT" in unavailable["diagnostics"][0]

        monkeypatch.setenv("TOKEN_COMPAT", "configured")
        assert service.catalog.capability(binding)["available"] is True
    finally:
        service.close()


def test_binding_capability_probes_required_python_modules(tmp_path: Path) -> None:
    service = DgxWorkerService(_settings(tmp_path))
    try:
        binding = service.catalog.get("system.preflight")
        binding.raw["executable_default"] = "python3"
        binding.raw["required_python_modules"] = ["json", "module_that_does_not_exist_lowpoly"]
        capability = service.catalog.capability(binding)
        assert capability["available"] is False
        assert capability["diagnostics"] == [
            "required Python module not importable: module_that_does_not_exist_lowpoly"
        ]
    finally:
        service.close()


def test_worker_names_and_resolves_same_origin_artifacts(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    service = DgxWorkerService(settings)
    try:
        upstream = settings.artifact_root / "upstream"
        upstream.mkdir(parents=True)
        manifest = upstream / "nested" / "manifest.json"
        manifest.parent.mkdir()
        manifest.write_text('{"schema_version":"1.0"}', encoding="utf-8")
        artifact = service._collect_artifacts(
            "upstream",
            service.catalog.get("system.preflight"),
            upstream,
        )[0]
        assert artifact["name"] == "nested/manifest.json"

        binding = service.catalog.get("missing.model")
        binding.raw["path_fields"] = ["inputs.path"]
        resolved, artifact_ids = service._resolve_input_artifacts(
            binding,
            {"inputs": {"path": artifact["uri"]}, "parameters": {}},
        )

        assert resolved["inputs"]["path"] == str(manifest.resolve())
        assert artifact_ids == [artifact["artifact_id"]]

        manifest.write_text("tampered", encoding="utf-8")
        with pytest.raises(ValueError, match="integrity check failed"):
            service._resolve_input_artifacts(
                binding,
                {"inputs": {"path": artifact["uri"]}, "parameters": {}},
            )
    finally:
        service.close()


def test_worker_does_not_resolve_cross_origin_artifact_url(tmp_path: Path) -> None:
    service = DgxWorkerService(_settings(tmp_path))
    try:
        binding = service.catalog.get("missing.model")
        binding.raw["path_fields"] = ["inputs.path"]
        url = "https://untrusted.invalid/v1/artifacts/job:0000/content"
        resolved, artifact_ids = service._resolve_input_artifacts(
            binding,
            {"inputs": {"path": url}, "parameters": {}},
        )
        assert resolved["inputs"]["path"] == url
        assert artifact_ids == []
        with pytest.raises(ValueError, match="outside allowlisted DGX roots"):
            service.catalog.validate_paths(binding, resolved)
    finally:
        service.close()


def test_preflight_uses_orchestrator_capability_closure_without_local_cuda(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.bindings_path.write_text(json.dumps({
        "schema_version": "1.0",
        "profile": "dgx_cuda",
        "tools": [{"name": "system.preflight", "version": "1.0.0", "kind": "builtin"}],
    }), encoding="utf-8")
    service = DgxWorkerService(settings)
    try:
        submitted = service.submit({
            "schema_version": "1.0", "tool": "system.preflight", "tool_version": "1.0.0",
            "client_request_id": "preflight", "idempotency_key": "preflight-1", "inputs": {}, "parameters": {},
        })
        terminal = service.wait(submitted["job_id"])
        assert terminal["status"] == "succeeded"
        runtime = terminal["provenance"]["runtime"]
        assert runtime["orchestrator_accelerator_required"] is False
        assert runtime["all_tools_available"] is True
    finally:
        service.close()


def test_http_health_and_auth(tmp_path: Path) -> None:
    settings = _settings(tmp_path, token="worker-secret")
    service = DgxWorkerService(settings)
    server = create_server(settings, service, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/healthz", timeout=2) as response:
            health = json.loads(response.read())
            assert health["ok"] is True
            assert health["role"] == "orchestrator"
        with pytest.raises(HTTPError) as denied:
            urlopen(base + "/v1/capabilities", timeout=2)
        assert denied.value.code == 401
        request = Request(base + "/v1/capabilities", headers={"Authorization": "Bearer worker-secret"})
        with urlopen(request, timeout=2) as response:
            assert json.loads(response.read())["profile"] == "dgx_cuda"
    finally:
        server.shutdown()
        server.server_close()
        service.close()


def test_provider_role_rejects_recursive_provider_binding(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.bindings_path.write_text(json.dumps({
        "schema_version": "1.0",
        "profile": "dgx_cuda",
        "provider_id": "fixture_provider",
        "tools": [{
            "name": "shape.fixture",
            "version": "1.0.0",
            "kind": "provider_http",
            "provider_id": "another_provider",
        }],
    }), encoding="utf-8")
    from dataclasses import replace

    with pytest.raises(ValueError, match="provider role cannot contain provider_http"):
        DgxWorkerService(replace(settings, role="provider", provider_id="fixture_provider"))


def test_agentd_execution_provider_excludes_recursive_model_routes(tmp_path: Path) -> None:
    settings = replace(_settings(tmp_path), agentd_execution_provider=True)
    payload = json.loads(settings.bindings_path.read_text(encoding="utf-8"))
    payload["tools"].append({
        "name": "shape.remote", "version": "1.0.0", "kind": "provider_http", "provider_id": "shape",
    })
    settings.bindings_path.write_text(json.dumps(payload), encoding="utf-8")
    service = DgxWorkerService(settings)
    try:
        assert {item["name"] for item in service.capabilities()["tools"]} == {"system.preflight", "missing.model"}
    finally:
        service.close()


def test_provider_role_rejects_binding_identity_mismatch(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.bindings_path.write_text(json.dumps({
        "schema_version": "1.0",
        "profile": "dgx_cuda",
        "provider_id": "wrong_provider",
        "tools": [{"name": "system.preflight", "version": "1.0.0", "kind": "builtin"}],
    }), encoding="utf-8")
    from dataclasses import replace

    with pytest.raises(ValueError, match="identity must match"):
        DgxWorkerService(replace(settings, role="provider", provider_id="fixture_provider"))
