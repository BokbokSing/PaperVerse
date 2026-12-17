from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from src.lowpoly_paper.platform.config import PlatformSettings
from src.lowpoly_paper.platform.gateway import create_gateway
from src.lowpoly_paper.platform.service import ToolService


DOMAIN_ROOT = Path(__file__).resolve().parents[1]
AGENT_ROOT = DOMAIN_ROOT.parent
PROJECT_ROOT = AGENT_ROOT.parent


def test_gateway_health_catalog_and_job(tmp_path: Path) -> None:
    settings = PlatformSettings(
        profile="mac_local", project_root=PROJECT_ROOT, catalog_path=AGENT_ROOT / "platform/contracts/tool_catalog.v1.json",
        state_root=tmp_path / "state", artifact_root=tmp_path / "artifacts", allowed_input_roots=(PROJECT_ROOT, tmp_path),
    )
    service = ToolService(settings)
    server = create_gateway(settings, service, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        health = json.loads(urllib.request.urlopen(base + "/healthz").read())
        assert health == {"ok": True, "profile": "mac_local"}
        request = {"schema_version": "1.0", "tool": "system.preflight", "tool_version": "1.0.0", "client_request_id": "http-test:preflight:1", "inputs": {}, "parameters": {}}
        response = urllib.request.urlopen(urllib.request.Request(base + "/v1/jobs", data=json.dumps(request).encode(), headers={"Content-Type": "application/json"}, method="POST"))
        job = json.loads(response.read())
        assert response.status == 202
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            current = json.loads(urllib.request.urlopen(base + f"/v1/jobs/{job['job_id']}").read())
            if current["status"] == "succeeded":
                break
            time.sleep(0.05)
        assert current["status"] == "succeeded"
        listed = json.loads(urllib.request.urlopen(base + "/v1/jobs?client_request_id_prefix=http-&limit=10").read())
        assert listed["count"] == 1
        assert listed["jobs"][0]["job_id"] == job["job_id"]
        by_run = json.loads(urllib.request.urlopen(base + "/v1/runs/http-test/jobs?limit=10").read())
        assert by_run["run_id"] == "http-test"
        assert by_run["jobs"][0]["job_id"] == job["job_id"]
        with pytest.raises(urllib.error.HTTPError) as missing_prefix:
            urllib.request.urlopen(base + "/v1/jobs")
        assert missing_prefix.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        service.close()
        thread.join(timeout=2)


@pytest.mark.parametrize(
    ("profile", "base_field", "token_field"),
    [
        ("mac_local", "orchestrator_base_url", "orchestrator_token"),
        ("dgx_cuda", "dgx_base_url", "dgx_token"),
    ],
)
def test_gateway_proxies_only_configured_execution_artifact_with_worker_auth(
    tmp_path: Path,
    profile: str,
    base_field: str,
    token_field: str,
) -> None:
    body = b"remote-glb-fixture"

    class RemoteHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Authorization") != "Bearer worker-token":
                self.send_response(401)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "model/gltf-binary")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    remote = ThreadingHTTPServer(("127.0.0.1", 0), RemoteHandler)
    remote_thread = threading.Thread(target=remote.serve_forever, daemon=True)
    remote_thread.start()
    remote_base = f"http://127.0.0.1:{remote.server_port}"

    class ArtifactService:
        def find_artifact(self, artifact_id):
            if artifact_id == "remote-model":
                uri = remote_base + "/v1/artifacts/remote-model/content"
            elif artifact_id == "wrong-host":
                uri = "https://untrusted.invalid/v1/artifacts/wrong-host/content"
            else:
                return None
            return {"artifact_id": artifact_id, "uri": uri, "media_type": "model/gltf-binary"}

    settings = PlatformSettings(
        profile=profile, project_root=PROJECT_ROOT, catalog_path=AGENT_ROOT / "platform/contracts/tool_catalog.v1.json",
        state_root=tmp_path / "state", artifact_root=tmp_path / "artifacts", allowed_input_roots=(tmp_path,),
        **{base_field: remote_base, token_field: "worker-token"},
    )
    gateway = create_gateway(settings, ArtifactService(), port=0)
    gateway_thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    gateway_thread.start()
    gateway_base = f"http://127.0.0.1:{gateway.server_port}"
    try:
        with urllib.request.urlopen(gateway_base + "/v1/artifacts/remote-model/content") as response:
            assert response.read() == body
            assert response.headers.get_content_type() == "model/gltf-binary"
        with pytest.raises(urllib.error.HTTPError) as denied:
            urllib.request.urlopen(gateway_base + "/v1/artifacts/wrong-host/content")
        assert denied.value.code == 403
    finally:
        gateway.shutdown()
        gateway.server_close()
        remote.shutdown()
        remote.server_close()
        gateway_thread.join(timeout=2)
        remote_thread.join(timeout=2)
