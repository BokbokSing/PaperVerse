from __future__ import annotations

import json
import mimetypes
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from urllib.error import HTTPError, URLError
from urllib.request import Request, url2pathname, urlopen

from .config import PlatformSettings
from .contracts import ContractError
from .security import ensure_allowed_path
from .service import ToolService


class GatewayHandler(BaseHTTPRequestHandler):
    service: ToolService
    settings: PlatformSettings
    server_version = "LowpolyToolGateway/1.0"

    def do_GET(self) -> None:
        if not self._authorized():
            return
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/healthz":
            self._json({"ok": True, "profile": self.settings.profile})
            return
        if path == "/v1/capabilities":
            self._json(self.service.capabilities())
            return
        if path == "/v1/tools":
            self._json(self.service.tool_catalog())
            return
        if path.startswith("/v1/runs/") and path.endswith("/jobs"):
            run_id = unquote(path.removeprefix("/v1/runs/").removesuffix("/jobs")).strip("/")
            query = parse_qs(parsed.query)
            try:
                limit = min(200, max(1, int(query.get("limit", ["100"])[0])))
                self._json(self.service.list_run_jobs(run_id, limit=limit))
            except ValueError as exc:
                self._error(400, "invalid_request", str(exc))
            return
        if path == "/v1/jobs":
            query = parse_qs(parsed.query)
            prefix = str(query.get("client_request_id_prefix", [""])[0])
            if not prefix:
                self._error(400, "invalid_request", "client_request_id_prefix is required")
                return
            try:
                limit = min(200, max(1, int(query.get("limit", ["100"])[0])))
                self._json(self.service.list_jobs(client_request_id_prefix=prefix, limit=limit))
            except ValueError as exc:
                self._error(400, "invalid_request", str(exc))
            return
        if path.startswith("/v1/jobs/"):
            job_id = unquote(path.removeprefix("/v1/jobs/")).strip("/")
            job = self.service.get(job_id)
            if not job:
                self._error(404, "job_not_found", "job not found")
            else:
                self._json(job)
            return
        if path.startswith("/v1/artifacts/"):
            remainder = unquote(path.removeprefix("/v1/artifacts/")).strip("/")
            content = remainder.endswith("/content")
            artifact_id = remainder.removesuffix("/content")
            artifact = self.service.find_artifact(artifact_id)
            if not artifact:
                self._error(404, "artifact_not_found", "artifact not found")
            elif content:
                self._serve_artifact(artifact)
            else:
                self._json(artifact)
            return
        self._error(404, "not_found", "route not found")

    def do_POST(self) -> None:
        if not self._authorized():
            return
        path = urlparse(self.path).path
        try:
            if path == "/v1/jobs":
                self._json(self.service.submit(self._read_json()), status=202)
                return
            if path.startswith("/v1/jobs/") and path.endswith("/cancel"):
                job_id = unquote(path.removeprefix("/v1/jobs/").removesuffix("/cancel")).strip("/")
                job = self.service.cancel(job_id)
                if not job:
                    self._error(404, "job_not_found", "job not found")
                else:
                    self._json(job, status=202)
                return
            self._error(404, "not_found", "route not found")
        except (ContractError, ValueError, json.JSONDecodeError) as exc:
            self._error(400, "invalid_request", str(exc))
        except Exception as exc:
            self._error(500, "internal_error", str(exc), retryable=False)

    def _authorized(self) -> bool:
        expected = self.settings.gateway_token
        if not expected:
            return True
        if secrets.compare_digest(self.headers.get("Authorization", ""), f"Bearer {expected}"):
            return True
        self._error(401, "unauthorized", "valid bearer token required")
        return False

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            raise ValueError("JSON request body required")
        if length > self.settings.max_request_bytes:
            raise ValueError("request body exceeds configured limit")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _serve_artifact(self, artifact: dict) -> None:
        uri = artifact.get("uri", "")
        parsed = urlparse(uri)
        if parsed.scheme in {"http", "https"}:
            self._proxy_remote_artifact(artifact, uri)
            return
        if parsed.scheme != "file":
            self._error(409, "remote_artifact", "artifact content uses an unsupported remote artifact service", details={"uri": uri})
            return
        path = Path(url2pathname(parsed.path)).resolve()
        allowed = (*self.settings.allowed_input_roots, self.settings.artifact_root.resolve())
        try:
            ensure_allowed_path(path, allowed)
        except ValueError as exc:
            self._error(403, "artifact_path_denied", str(exc))
            return
        size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", artifact.get("media_type") or mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                self.wfile.write(chunk)

    def _proxy_remote_artifact(self, artifact: dict, uri: str) -> None:
        configured = urlparse(self.settings.remote_base_url)
        target = urlparse(uri)
        if not configured.scheme or (target.scheme, target.netloc) != (configured.scheme, configured.netloc):
            self._error(403, "remote_artifact_denied", "remote artifact host is not the configured execution service")
            return
        headers = {}
        if self.settings.remote_token:
            headers["Authorization"] = f"Bearer {self.settings.remote_token}"
        try:
            with urlopen(Request(uri, headers=headers), timeout=self.settings.dgx_timeout_seconds) as response:
                content_type = response.headers.get("Content-Type") or artifact.get("media_type") or "application/octet-stream"
                content_length = response.headers.get("Content-Length")
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                if content_length:
                    self.send_header("Content-Length", content_length)
                self.end_headers()
                while chunk := response.read(1024 * 1024):
                    self.wfile.write(chunk)
        except (HTTPError, URLError, TimeoutError) as exc:
            self._error(502, "remote_artifact_unavailable", f"configured execution artifact could not be read: {type(exc).__name__}", retryable=True)

    def _json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, code: str, message: str, *, retryable: bool = False, details: dict | None = None) -> None:
        self._json({"error": {"code": code, "message": message, "retryable": retryable, "details": details or {}}}, status=status)

    def log_message(self, format: str, *args) -> None:
        return


def create_gateway(settings: PlatformSettings, service: ToolService | None = None, *, host: str = "127.0.0.1", port: int = 8790) -> ThreadingHTTPServer:
    active_service = service or ToolService(settings)
    handler = type("ConfiguredGatewayHandler", (GatewayHandler,), {"service": active_service, "settings": settings})
    server = ThreadingHTTPServer((host, port), handler)
    server.tool_service = active_service  # type: ignore[attr-defined]
    return server
