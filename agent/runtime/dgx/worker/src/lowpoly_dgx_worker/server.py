from __future__ import annotations

import argparse
import json
import mimetypes
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from .config import WorkerSettings
from .service import DgxWorkerService


class WorkerHandler(BaseHTTPRequestHandler):
    settings: WorkerSettings
    service: DgxWorkerService
    server_version = "LowpolyRuntimeAPI/1.0"

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/healthz":
            self._json(self.service.health())
            return
        if not self._authorized():
            return
        if path == "/v1/capabilities":
            self._json(self.service.capabilities())
            return
        if path.startswith("/v1/jobs/"):
            job_id = unquote(path.removeprefix("/v1/jobs/")).strip("/")
            job = self.service.get(job_id)
            if job:
                self._json(job)
            else:
                self._error(404, "job_not_found", "job not found")
            return
        if path.startswith("/v1/artifacts/") and path.endswith("/content"):
            artifact_id = unquote(path.removeprefix("/v1/artifacts/").removesuffix("/content")).strip("/")
            found = self.service.artifact(artifact_id)
            if not found:
                self._error(404, "artifact_not_found", "artifact not found")
                return
            artifact, local_path = found
            self.send_response(200)
            self.send_header("Content-Type", artifact.get("media_type") or mimetypes.guess_type(local_path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(local_path.stat().st_size))
            self.end_headers()
            with local_path.open("rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    self.wfile.write(chunk)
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
                if job:
                    self._json(job, status=202)
                else:
                    self._error(404, "job_not_found", "job not found")
                return
            self._error(404, "not_found", "route not found")
        except (ValueError, json.JSONDecodeError) as exc:
            self._error(400, "invalid_request", str(exc))
        except Exception as exc:
            self._error(500, "internal_error", str(exc))

    def do_DELETE(self) -> None:
        if not self._authorized():
            return
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path.startswith("/v1/artifacts/") and not path.endswith("/content"):
                artifact_id = unquote(path.removeprefix("/v1/artifacts/")).strip("/")
                expected = str((parse_qs(parsed.query).get("expected_sha256") or [""])[0])
                self._json(self.service.delete_artifact(artifact_id, expected))
                return
            self._error(404, "not_found", "route not found")
        except ValueError as exc:
            self._error(409, "artifact_delete_precondition_failed", str(exc))
        except Exception as exc:
            self._error(500, "internal_error", str(exc))

    def _authorized(self) -> bool:
        expected = self.settings.token
        if not expected or secrets.compare_digest(self.headers.get("Authorization", ""), f"Bearer {expected}"):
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

    def _json(self, payload: dict, *, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, code: str, message: str) -> None:
        self._json({"error": {"code": code, "message": message, "retryable": False, "details": {}}}, status=status)

    def log_message(self, format: str, *args) -> None:
        return


def create_server(settings: WorkerSettings, service: DgxWorkerService | None = None, *, host: str = "0.0.0.0", port: int = 8791) -> ThreadingHTTPServer:
    active = service or DgxWorkerService(settings)
    handler = type("ConfiguredDgxWorkerHandler", (WorkerHandler,), {"settings": settings, "service": active})
    server = ThreadingHTTPServer((host, port), handler)
    server.worker_service = active  # type: ignore[attr-defined]
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a low-poly domain Orchestrator or isolated model Provider API.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8791)
    args = parser.parse_args(argv)
    settings = WorkerSettings.from_env()
    server = create_server(settings, host=args.host, port=args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.worker_service.close()  # type: ignore[attr-defined]
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
