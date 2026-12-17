from __future__ import annotations

import json
import hashlib
import socket
import sys
import threading
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

from lowpoly_dgx_worker.config import WorkerSettings
from lowpoly_dgx_worker.server import create_server
from lowpoly_dgx_worker.service import DgxWorkerService


PROJECT_ROOT = Path(__file__).resolve().parents[5]
DOMAIN_SRC = PROJECT_ROOT / "agent/domain/src"
if str(DOMAIN_SRC) not in sys.path:
    sys.path.insert(0, str(DOMAIN_SRC))

from lowpoly_paper.platform.config import PlatformSettings  # noqa: E402
from lowpoly_paper.platform.gateway import create_gateway  # noqa: E402
from lowpoly_paper.platform.service import ToolService  # noqa: E402


def test_worker_artifact_delete_requires_matching_sha256(tmp_path: Path) -> None:
    bindings = tmp_path / "bindings.json"
    bindings.write_text(json.dumps({
        "schema_version": "1.0", "profile": "dgx_cuda", "provider_id": "fixture", "tools": [],
    }), encoding="utf-8")
    settings = _settings(
        tmp_path, bindings, role="provider", provider_id="fixture",
        public_base_url="http://127.0.0.1:1",
    )
    service = DgxWorkerService(settings)
    job_id, artifact_id = "job-delete", "artifact-delete"
    content = settings.artifact_root / job_id / "result.bin"
    content.parent.mkdir(parents=True)
    content.write_bytes(b"preserve-unless-hash-matches")
    digest = hashlib.sha256(content.read_bytes()).hexdigest()
    index = service.artifact_index_root / "job-delete_0000.json"
    index.write_text(json.dumps({
        "artifact": {"artifact_id": artifact_id, "sha256": digest},
        "job_id": job_id, "relative_path": "result.bin",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="precondition"):
        service.delete_artifact(artifact_id, "0" * 64)
    assert content.is_file()
    deleted = service.delete_artifact(artifact_id, digest)
    assert deleted["state"] == "deleted"
    assert not content.exists()
    assert service.delete_artifact(artifact_id, digest)["state"] == "already_deleted"
    service.close()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def _settings(
    root: Path,
    bindings: Path,
    *,
    role: str,
    provider_id: str = "",
    registry: Path | None = None,
    token: str = "",
    public_base_url: str,
    runtime_profile: str = "dgx_cuda",
) -> WorkerSettings:
    inputs = root / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    artifacts = root / "artifacts"
    return WorkerSettings(
        project_root=root,
        bindings_path=bindings,
        state_root=root / "state",
        artifact_root=artifacts,
        allowed_input_roots=(inputs, artifacts),
        token=token,
        public_base_url=public_base_url,
        role=role,
        provider_id=provider_id,
        provider_registry_path=registry,
        provider_poll_seconds=0.02,
        provider_timeout_seconds=5.0,
        runtime_profile=runtime_profile,
    )


@pytest.mark.parametrize("runtime_profile", ["mac_local", "dgx_cuda"])
def test_orchestrator_calls_independent_provider_and_mirrors_artifact(tmp_path: Path, runtime_profile: str) -> None:
    provider_root = tmp_path / "provider"
    provider_root.mkdir()
    provider_bindings = provider_root / "bindings.json"
    provider_bindings.write_text(json.dumps({
        "schema_version": "1.0",
        "profile": runtime_profile,
        "provider_id": "fixture_provider",
        "tools": [{
            "name": "artifact.inspect",
            "version": "1.0.0",
            "kind": "builtin",
            "path_fields": ["inputs.path"],
        }],
    }), encoding="utf-8")
    provider_port = _free_port()
    provider_base = f"http://127.0.0.1:{provider_port}"
    provider_settings = _settings(
        provider_root,
        provider_bindings,
        role="provider",
        provider_id="fixture_provider",
        token="provider-secret",
        public_base_url=provider_base,
        runtime_profile=runtime_profile,
    )
    inspected = provider_root / "inputs" / "mesh.glb"
    inspected.write_bytes(b"fixture-model")
    provider_service = DgxWorkerService(provider_settings)
    provider_server = create_server(provider_settings, provider_service, host="127.0.0.1", port=provider_port)
    provider_thread = threading.Thread(target=provider_server.serve_forever, daemon=True)
    provider_thread.start()

    orchestrator_root = tmp_path / "orchestrator"
    orchestrator_root.mkdir()
    orchestrator_bindings = orchestrator_root / "bindings.json"
    orchestrator_bindings.write_text(json.dumps({
        "schema_version": "1.0",
        "profile": runtime_profile,
        "tools": [{
            "name": "artifact.inspect",
            "version": "1.0.0",
            "kind": "provider_http",
            "provider_id": "fixture_provider",
            "path_fields": ["inputs.path"],
        }],
    }), encoding="utf-8")
    registry = orchestrator_root / "providers.json"
    registry.write_text(json.dumps({
        "schema_version": "1.0",
        "providers": [{
            "provider_id": "fixture_provider",
            "base_url_env": "UNUSED_FIXTURE_PROVIDER_URL",
            "base_url_default": provider_base,
            "token_env": "FIXTURE_PROVIDER_TOKEN",
            "tools": [{"name": "artifact.inspect", "version": "1.0.0"}],
        }],
    }), encoding="utf-8")

    import os

    previous = os.environ.get("FIXTURE_PROVIDER_TOKEN")
    os.environ["FIXTURE_PROVIDER_TOKEN"] = "provider-secret"
    orchestrator_settings = _settings(
        orchestrator_root,
        orchestrator_bindings,
        role="orchestrator",
        registry=registry,
        public_base_url="http://127.0.0.1:8791",
        runtime_profile=runtime_profile,
    )
    from dataclasses import replace

    orchestrator_settings = replace(
        orchestrator_settings,
        allowed_input_roots=(provider_root / "inputs", orchestrator_settings.artifact_root),
    )
    shared_input = inspected
    orchestrator_service = DgxWorkerService(orchestrator_settings)
    try:
        capabilities = orchestrator_service.capabilities()
        assert capabilities["role"] == "orchestrator"
        assert capabilities["tools"][0]["available"] is True
        submitted = orchestrator_service.submit({
            "schema_version": "1.0",
            "tool": "artifact.inspect",
            "tool_version": "1.0.0",
            "client_request_id": "provider-integration",
            "idempotency_key": "provider-integration-1",
            "inputs": {"path": str(shared_input)},
            "parameters": {},
        })
        terminal = orchestrator_service.wait(submitted["job_id"], timeout=10)
        assert terminal["status"] == "succeeded"
        assert terminal["provenance"]["backend"] == "provider_http"
        assert terminal["provenance"]["provider_id"] == "fixture_provider"
        mirrored_files = list((orchestrator_settings.artifact_root / submitted["job_id"]).glob("provider_*"))
        assert mirrored_files
        assert any(path.read_bytes() for path in mirrored_files)
        assert all(artifact["producer"]["profile"] == runtime_profile for artifact in terminal["artifacts"])
    finally:
        orchestrator_service.close()
        provider_server.shutdown()
        provider_server.server_close()
        provider_service.close()
        if previous is None:
            os.environ.pop("FIXTURE_PROVIDER_TOKEN", None)
        else:
            os.environ["FIXTURE_PROVIDER_TOKEN"] = previous


def test_orchestrator_retains_failed_provider_diagnostic_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_root = tmp_path / "provider"
    provider_root.mkdir()
    failure_script = provider_root / "fail_with_artifacts.py"
    failure_script.write_text(
        """import argparse, json
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
(args.output / 'quality_report.json').write_text(json.dumps({'status': 'failed_quality_gate'}))
(args.output / 'diagnostic_mesh.glb').write_bytes(b'real-diagnostic-mesh')
raise SystemExit(2)
""",
        encoding="utf-8",
    )
    provider_bindings = provider_root / "bindings.json"
    provider_bindings.write_text(json.dumps({
        "schema_version": "1.0",
        "profile": "mac_local",
        "provider_id": "fixture_provider",
        "tools": [{
            "name": "shape.failure_probe",
            "version": "1.0.0",
            "kind": "subprocess",
            "executable_default": sys.executable,
            "script": "fail_with_artifacts.py",
            "argv": ["--output", "${job.output_dir}"],
        }],
    }), encoding="utf-8")
    provider_port = _free_port()
    provider_base = f"http://127.0.0.1:{provider_port}"
    provider_settings = _settings(
        provider_root,
        provider_bindings,
        role="provider",
        provider_id="fixture_provider",
        token="provider-secret",
        public_base_url=provider_base,
        runtime_profile="mac_local",
    )
    provider_service = DgxWorkerService(provider_settings)
    provider_server = create_server(provider_settings, provider_service, host="127.0.0.1", port=provider_port)
    provider_thread = threading.Thread(target=provider_server.serve_forever, daemon=True)
    provider_thread.start()

    orchestrator_root = tmp_path / "orchestrator"
    orchestrator_root.mkdir()
    orchestrator_bindings = orchestrator_root / "bindings.json"
    orchestrator_bindings.write_text(json.dumps({
        "schema_version": "1.0",
        "profile": "mac_local",
        "tools": [{
            "name": "shape.failure_probe",
            "version": "1.0.0",
            "kind": "provider_http",
            "provider_id": "fixture_provider",
        }],
    }), encoding="utf-8")
    registry = orchestrator_root / "providers.json"
    registry.write_text(json.dumps({
        "schema_version": "1.0",
        "providers": [{
            "provider_id": "fixture_provider",
            "base_url_default": provider_base,
            "token_env": "FIXTURE_FAILURE_PROVIDER_TOKEN",
            "tools": [{"name": "shape.failure_probe", "version": "1.0.0"}],
        }],
    }), encoding="utf-8")
    monkeypatch.setenv("FIXTURE_FAILURE_PROVIDER_TOKEN", "provider-secret")
    orchestrator_settings = _settings(
        orchestrator_root,
        orchestrator_bindings,
        role="orchestrator",
        registry=registry,
        public_base_url="http://127.0.0.1:8791",
        runtime_profile="mac_local",
    )
    orchestrator_service = DgxWorkerService(orchestrator_settings)
    try:
        submitted = orchestrator_service.submit({
            "schema_version": "1.0",
            "tool": "shape.failure_probe",
            "tool_version": "1.0.0",
            "client_request_id": "failed-provider-artifacts",
            "idempotency_key": "failed-provider-artifacts",
            "inputs": {},
            "parameters": {},
        })
        terminal = orchestrator_service.wait(submitted["job_id"], timeout=10)
        names = {artifact["name"] for artifact in terminal["artifacts"]}

        assert terminal["status"] == "failed"
        assert terminal["provenance"]["backend"] == "provider_http"
        assert any(name.endswith("quality_report.json") for name in names)
        assert any(name.endswith("diagnostic_mesh.glb") for name in names)
        assert "provider_job.json" in names
        assert terminal["error"]["details"]["downloaded_diagnostic_artifacts"]
    finally:
        orchestrator_service.close()
        provider_server.shutdown()
        provider_server.server_close()
        provider_service.close()


def test_gateway_exposes_provider_unavailable_diagnostic_before_tool_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider_root = tmp_path / "provider"
    provider_root.mkdir()
    provider_bindings = provider_root / "bindings.json"
    provider_bindings.write_text(json.dumps({
        "schema_version": "1.0",
        "profile": "mac_local",
        "provider_id": "hunyuan_shape",
        "tools": [{
            "name": "shape.hunyuan3d_2mv",
            "version": "1.0.0",
            "kind": "subprocess",
            "executable_default": "python3",
            "script": "missing_hunyuan_shape.py",
            "required_paths": ["weights/missing.safetensors"],
        }],
    }), encoding="utf-8")
    provider_port = _free_port()
    provider_base = f"http://127.0.0.1:{provider_port}"
    provider_settings = _settings(
        provider_root, provider_bindings, role="provider", provider_id="hunyuan_shape",
        token="provider-secret", public_base_url=provider_base, runtime_profile="mac_local",
    )
    provider_service = DgxWorkerService(provider_settings)
    provider_server = create_server(provider_settings, provider_service, host="127.0.0.1", port=provider_port)
    provider_thread = threading.Thread(target=provider_server.serve_forever, daemon=True)
    provider_thread.start()

    orchestrator_root = tmp_path / "orchestrator"
    orchestrator_root.mkdir()
    orchestrator_bindings = orchestrator_root / "bindings.json"
    orchestrator_bindings.write_text(json.dumps({
        "schema_version": "1.0",
        "profile": "mac_local",
        "tools": [{
            "name": "shape.hunyuan3d_2mv",
            "version": "1.0.0",
            "kind": "provider_http",
            "provider_id": "hunyuan_shape",
        }],
    }), encoding="utf-8")
    registry = orchestrator_root / "providers.json"
    registry.write_text(json.dumps({
        "schema_version": "1.0",
        "providers": [{
            "provider_id": "hunyuan_shape",
            "base_url_default": provider_base,
            "token_env": "FIXTURE_SHAPE_PROVIDER_TOKEN",
            "tools": [{"name": "shape.hunyuan3d_2mv", "version": "1.0.0"}],
        }],
    }), encoding="utf-8")
    monkeypatch.setenv("FIXTURE_SHAPE_PROVIDER_TOKEN", "provider-secret")
    orchestrator_port = _free_port()
    orchestrator_base = f"http://127.0.0.1:{orchestrator_port}"
    orchestrator_settings = _settings(
        orchestrator_root, orchestrator_bindings, role="orchestrator", registry=registry,
        token="orchestrator-secret", public_base_url=orchestrator_base, runtime_profile="mac_local",
    )
    orchestrator_service = DgxWorkerService(orchestrator_settings)
    orchestrator_server = create_server(orchestrator_settings, orchestrator_service, host="127.0.0.1", port=orchestrator_port)
    orchestrator_thread = threading.Thread(target=orchestrator_server.serve_forever, daemon=True)
    orchestrator_thread.start()

    gateway_port = _free_port()
    gateway_settings = PlatformSettings(
        profile="mac_local",
        project_root=PROJECT_ROOT,
        catalog_path=PROJECT_ROOT / "agent/platform/contracts/tool_catalog.v1.json",
        state_root=tmp_path / "gateway-state",
        artifact_root=tmp_path / "gateway-artifacts",
        allowed_input_roots=(tmp_path,),
        gateway_token="gateway-secret",
        orchestrator_base_url=orchestrator_base,
        orchestrator_token="orchestrator-secret",
        dgx_poll_seconds=0.02,
        dgx_timeout_seconds=3,
    )
    gateway_service = ToolService(gateway_settings)
    gateway_server = create_gateway(gateway_settings, gateway_service, host="127.0.0.1", port=gateway_port)
    gateway_thread = threading.Thread(target=gateway_server.serve_forever, daemon=True)
    gateway_thread.start()
    try:
        request = Request(
            f"http://127.0.0.1:{gateway_port}/v1/capabilities",
            headers={"Authorization": "Bearer gateway-secret"},
        )
        with urlopen(request, timeout=5) as response:
            payload = json.loads(response.read())
        tools = {item["name"]: item for item in payload["tools"]}
        shape = tools["shape.hunyuan3d_2mv"]
        assert shape["available"] is False
        assert shape["provider_id"] == "hunyuan_shape"
        assert any("missing_hunyuan_shape.py" in item or "missing.safetensors" in item for item in shape["diagnostics"])
        assert tools["quality.review"]["available"] is False
        assert any("does not expose" in item for item in tools["quality.review"]["diagnostics"])
    finally:
        gateway_server.shutdown()
        gateway_server.server_close()
        gateway_service.close()
        orchestrator_server.shutdown()
        orchestrator_server.server_close()
        orchestrator_service.close()
        provider_server.shutdown()
        provider_server.server_close()
        provider_service.close()
