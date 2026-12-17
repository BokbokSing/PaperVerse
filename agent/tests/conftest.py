from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import pytest

from lowpoly_agent.config import AgentSettings


class FakeGatewayHandler(BaseHTTPRequestHandler):
    long_text = ("long report line\n" * 4096).encode("utf-8")
    run_jobs = []
    job = {
        "schema_version": "1.0",
        "job_id": "job_fake1234",
        "tool": "system.preflight",
        "tool_version": "1.0.0",
        "profile": "mac_local",
        "status": "succeeded",
        "artifacts": [],
        "diagnostics": [],
        "provenance": {},
        "error": None,
    }
    artifact_job = {
        "schema_version": "1.0",
        "job_id": "job_artifact1234",
        "tool": "shape.hunyuan3d_2mv",
        "tool_version": "1.0.0",
        "profile": "mac_local",
        "status": "succeeded",
        "artifacts": [{
            "artifact_id": "artifact_model1234",
            "kind": "model",
            "label": "Evidence mesh",
            "uri": "evidence.glb",
            "media_type": "model/gltf-binary",
            "size_bytes": 128,
            "sha256": "fixture",
        }],
        "diagnostics": [],
        "provenance": {},
        "error": None,
    }

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/healthz":
            self._json({"ok": True, "profile": "mac_local"})
        elif parsed.path == "/v1/capabilities":
            self._json({"schema_version": "1.0", "profile": "mac_local", "tools": [{"name": "system.preflight", "version": "1.0.0", "available": True}]})
        elif parsed.path == "/v1/jobs":
            prefix = parse_qs(parsed.query).get("client_request_id_prefix", [""])[0]
            jobs = [
                job for job in self.run_jobs
                if str((job.get("provenance") or {}).get("client_request_id") or "").startswith(prefix)
            ]
            self._json({"schema_version": "1.0", "client_request_id_prefix": prefix, "count": len(jobs), "jobs": jobs})
        elif parsed.path.startswith("/v1/runs/") and parsed.path.endswith("/jobs"):
            run_id = unquote(parsed.path.removeprefix("/v1/runs/").removesuffix("/jobs")).strip("/")
            prefix = f"{run_id}:"
            jobs = [
                job for job in self.run_jobs
                if str((job.get("provenance") or {}).get("client_request_id") or "").startswith(prefix)
            ]
            self._json({"schema_version": "1.0", "run_id": run_id, "client_request_id_prefix": prefix, "count": len(jobs), "jobs": jobs})
        elif parsed.path == "/v1/jobs/job_fake1234":
            self._json(self.job)
        elif parsed.path == "/v1/jobs/job_artifact1234":
            self._json(self.artifact_job)
        elif parsed.path == "/v1/artifacts/artifact_longtext1234":
            self._json({
                "artifact_id": "artifact_longtext1234",
                "name": "full_report.json",
                "uri": "file:///fixture/full_report.json",
                "media_type": "application/json",
                "size_bytes": len(self.long_text),
                "sha256": "fixture-long-report",
            })
        elif parsed.path == "/v1/artifacts/artifact_longtext1234/content":
            self._bytes(self.long_text, "application/json")
        elif parsed.path.startswith("/v1/jobs/"):
            job_id = unquote(parsed.path.removeprefix("/v1/jobs/"))
            job = next((item for item in self.run_jobs if item.get("job_id") == job_id), None)
            self._json(job or {"error": {"code": "not_found", "message": "not found"}}, status=200 if job else 404)
        else:
            self._json({"error": {"code": "not_found", "message": "not found"}}, status=404)

    def do_POST(self):
        if self.path.startswith("/v1/runs/") and self.path.endswith("/artifacts/hold"):
            return self._json({"held": 0, "reason": "test fixture"})
        if self.path == "/v1/jobs":
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            assert payload["tool"] == "system.preflight"
            self._json(self.job, status=202)
        else:
            self._json({"error": {"code": "not_found", "message": "not found"}}, status=404)

    def _json(self, payload, status=200):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _bytes(self, data, media_type):
        self.send_response(200)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        return


@pytest.fixture
def fake_gateway():
    FakeGatewayHandler.run_jobs = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeGatewayHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        FakeGatewayHandler.run_jobs = []
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.fixture
def settings(tmp_path: Path, fake_gateway: str) -> AgentSettings:
    root = Path(__file__).resolve().parents[1]
    return AgentSettings(
        agent_root=root,
        state_root=tmp_path / "state",
        web_root=root / "web",
        contracts_root=root / "contracts" / "schemas",
        tool_gateway_url=fake_gateway,
        nemohermes_path=tmp_path / "missing-nemohermes.js",
        event_ingress_token="event-secret",
    )
