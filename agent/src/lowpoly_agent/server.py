from __future__ import annotations

import argparse
import json
import mimetypes
import secrets
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .config import AgentSettings
from .contracts import ContractError
from .gateway_client import GatewayError
from .service import AgentWorkbenchService


def _boolean_field(value: object, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value or "").strip().lower()
    if normalized in {"", "0", "false", "no", "off"}:
        return False
    if normalized in {"1", "true", "yes", "on"}:
        return True
    raise ContractError(f"{name} must be a boolean")


class WorkbenchHandler(BaseHTTPRequestHandler):
    settings: AgentSettings
    service: AgentWorkbenchService
    server_version = "LowpolyAgentWorkbench/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/healthz":
                self._json(self.service.health())
                return
            if path == "/api/v2/capabilities":
                self._json(self.service.capabilities())
                return
            if path == "/api/v2/projects":
                projects = self.service.list_projects()
                self._json({"projects": projects, "count": len(projects)})
                return
            if path == "/api/v2/runs":
                view = parse_qs(parsed.query).get("view", ["full"])[0]
                runs = (
                    self.service.list_run_summaries()
                    if view == "summary"
                    else self.service.list_runs()
                )
                self._json({"runs": runs, "count": len(runs)})
                return
            parts = path.strip("/").split("/")
            if len(parts) == 4 and parts[:3] == ["api", "v2", "projects"]:
                project = self.service.get_project(unquote(parts[3]))
                if not project:
                    self._error(404, "project_not_found", "project not found")
                else:
                    self._json(project)
                return
            if len(parts) >= 4 and parts[:3] == ["api", "v2", "runs"]:
                run_id = unquote(parts[3])
                if len(parts) == 4:
                    run = self.service.get_run(run_id)
                    if not run:
                        self._error(404, "run_not_found", "run not found")
                    else:
                        self._json(run)
                    return
                if len(parts) == 5 and parts[4] == "events":
                    after = max(0, int(parse_qs(parsed.query).get("after", ["0"])[0]))
                    self._json({"run_id": run_id, "events": self.service.list_events(run_id, after)})
                    return
                if len(parts) == 5 and parts[4] == "decisions":
                    self._json({"run_id": run_id, "decisions": self.service.list_decisions(run_id)})
                    return
                if len(parts) == 6 and parts[4:] == ["events", "stream"]:
                    self._stream_events(run_id, parsed)
                    return
                if len(parts) == 5 and parts[4] == "viewer-manifest":
                    self._json(self.service.viewer_manifest(run_id))
                    return
                if len(parts) == 5 and parts[4] == "gateway-jobs":
                    self._json(self.service.gateway_jobs(run_id))
                    return
            if len(parts) == 6 and parts[:3] == ["api", "v2", "sources"] and parts[5] in {"view", "download"}:
                self._serve_source(unquote(parts[3]), unquote(parts[4]), download=parts[5] == "download")
                return
            if len(parts) == 5 and parts[:3] == ["api", "v2", "gateway-artifacts"] and parts[4] in {"view", "download"}:
                self._serve_gateway_artifact(unquote(parts[3]), download=parts[4] == "download")
                return
            if path == "/" or path == "/index.html":
                self._serve_static(self.settings.web_root / "index.html")
                return
            if path.startswith("/static/"):
                self._serve_static(self.settings.web_root / path.removeprefix("/static/"))
                return
            # Angular emits hashed bundles and public assets at the web root.
            # Unknown extension-less routes fall back to index.html for SPA navigation.
            relative = path.lstrip("/")
            if relative and "." in Path(relative).name:
                self._serve_static(self.settings.web_root / relative)
                return
            if not path.startswith("/api/"):
                self._serve_static(self.settings.web_root / "index.html")
                return
            self._error(404, "not_found", "route not found")
        except GatewayError as exc:
            self._error(502, exc.code, str(exc), retryable=exc.retryable)
        except (ContractError, ValueError) as exc:
            self._error(400, "invalid_request", str(exc))
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            self._error(500, "internal_error", str(exc))

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        parts = path.strip("/").split("/")
        try:
            if path == "/api/v2/system/agent-attestation":
                self._json(self.service.attest_agent(), status=202)
                return
            if path == "/api/v2/projects":
                fields, files = self._read_project_request()
                project = self.service.create_project(
                    mode=str(fields.get("mode") or "text"),
                    prompt=str(fields.get("prompt") or ""),
                    files=files,
                    manufacturing_route=str(fields.get("manufacturing_route") or "template"),
                    include_cross_view_cartoon=_boolean_field(
                        fields.get("include_cross_view_cartoon"),
                        name="include_cross_view_cartoon",
                    ),
                )
                self._json(project, status=201)
                return
            if len(parts) == 5 and parts[:3] == ["api", "v2", "projects"] and parts[4:] == ["runs"]:
                payload = self._read_json(default={})
                run = self.service.start_run(
                    unquote(parts[3]),
                    execution_profile=str(payload.get("execution_profile") or "mac_local"),
                )
                self._json(run, status=202)
                return
            if len(parts) == 5 and parts[:3] == ["api", "v2", "runs"] and parts[4] == "decisions":
                self._json(self.service.apply_decision(unquote(parts[3]), self._read_json()), status=202)
                return
            if len(parts) == 5 and parts[:3] == ["api", "v2", "runs"] and parts[4] == "chat":
                payload = self._read_json()
                self._json(
                    self.service.chat_about_run(
                        unquote(parts[3]), str(payload.get("message") or ""),
                    )
                )
                return
            if len(parts) == 6 and parts[:3] == ["api", "v2", "internal"] and parts[3] == "runs" and parts[5] == "agent-events":
                if not self._event_ingress_authorized():
                    return
                self._json(self.service.ingest_agent_event(unquote(parts[4]), self._read_json()), status=202)
                return
            self._error(404, "not_found", "route not found")
        except ContractError as exc:
            self._error(400, "invalid_request", str(exc))
        except GatewayError as exc:
            self._error(502, exc.code, str(exc), retryable=exc.retryable)
        except (ValueError, json.JSONDecodeError) as exc:
            self._error(400, "invalid_request", str(exc))
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            self._error(500, "internal_error", str(exc))

    def _read_project_request(self) -> tuple[dict[str, str], list[dict]]:
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            payload = self._read_json()
            return {"mode": str(payload.get("mode", "text")), "prompt": str(payload.get("prompt", ""))}, []
        if "boundary=" not in content_type:
            raise ValueError("multipart boundary is required")
        boundary = content_type.split("boundary=", 1)[1].strip().strip('"').encode("utf-8")
        length = int(self.headers.get("Content-Length", "0"))
        if length > self.settings.max_upload_bytes * 12:
            raise ValueError("request body exceeds upload limit")
        body = self.rfile.read(length)
        fields: dict[str, str] = {}
        files: list[dict] = []
        for part in body.split(b"--" + boundary):
            part = part.strip(b"\r\n")
            if not part or part == b"--" or b"\r\n\r\n" not in part:
                continue
            raw_headers, data = part.split(b"\r\n\r\n", 1)
            if data.endswith(b"\r\n"):
                data = data[:-2]
            headers = raw_headers.decode("utf-8", "replace").split("\r\n")
            disposition = next((line for line in headers if line.lower().startswith("content-disposition:")), "")
            params = _parse_disposition(disposition)
            name = params.get("name", "")
            filename = params.get("filename")
            content_header = next((line for line in headers if line.lower().startswith("content-type:")), "")
            media_type = content_header.split(":", 1)[1].strip() if ":" in content_header else "application/octet-stream"
            if filename:
                files.append({"field": name, "filename": filename, "media_type": media_type, "data": data})
            elif name:
                fields[name] = data.decode("utf-8", "replace")
        return fields, files

    def _read_json(self, default=None) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            if default is not None:
                return default
            raise ValueError("JSON request body required")
        if length > 2_000_000:
            raise ValueError("JSON request body exceeds limit")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    def _stream_events(self, run_id: str, parsed) -> None:
        if not self.service.get_run(run_id):
            self._error(404, "run_not_found", "run not found")
            return
        query_after = int(parse_qs(parsed.query).get("after", ["0"])[0])
        header_after = int(self.headers.get("Last-Event-ID", "0") or "0")
        sequence = max(0, query_after, header_after)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        deadline = time.monotonic() + 20
        try:
            while time.monotonic() < deadline:
                events = self.service.events.wait(run_id, after=sequence, timeout=5)
                if not events:
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
                    continue
                for event in events:
                    sequence = int(event["sequence"])
                    encoded = json.dumps(event, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                    self.wfile.write(f"id: {sequence}\nevent: agent_event\ndata: ".encode("utf-8") + encoded + b"\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return

    def _serve_source(self, project_id: str, artifact_id: str, *, download: bool) -> None:
        path, source = self.service.source_path(project_id, artifact_id)
        self._serve_path(path, source.get("media_type") or "application/octet-stream", download=download, filename=source.get("filename"))

    def _serve_gateway_artifact(self, artifact_id: str, *, download: bool) -> None:
        metadata = self.service.gateway.artifact_metadata(artifact_id)
        filename = str(metadata.get("name") or metadata.get("label") or "").strip()
        if not filename:
            filename = Path(str(metadata.get("uri") or artifact_id)).name or artifact_id
        declared_media_type = str(metadata.get("media_type") or mimetypes.guess_type(filename)[0] or "application/octet-stream")
        max_bytes = None
        if not download and _is_text_artifact(declared_media_type, filename):
            max_bytes = self.settings.text_preview_max_bytes
        data, media_type, truncated = self.service.gateway.artifact_content(artifact_id, max_bytes=max_bytes)
        response_media_type = media_type or declared_media_type
        extra_headers = {
            "X-Content-Truncated": "true" if truncated else "false",
            "X-Original-Size": str(int(metadata.get("size_bytes") or len(data))),
        }
        if metadata.get("sha256"):
            extra_headers["X-Artifact-Sha256"] = str(metadata["sha256"])
        if max_bytes is not None:
            extra_headers["X-Preview-Limit"] = str(max_bytes)
        if truncated:
            marker = f"\n\n[Preview truncated at {max_bytes} bytes. Download the complete file.]\n".encode("utf-8")
            data += marker
            response_media_type = "text/plain; charset=utf-8"
        self._serve_bytes(
            data,
            response_media_type,
            download=download,
            filename=filename,
            extra_headers=extra_headers,
        )

    def _serve_static(self, path: Path) -> None:
        root = self.settings.web_root.resolve()
        target = path.resolve()
        if root not in [target, *target.parents] or not target.is_file():
            self._error(404, "static_not_found", "static file not found")
            return
        self._serve_path(target, mimetypes.guess_type(target.name)[0] or "application/octet-stream", download=False, filename=target.name)

    def _serve_path(self, path: Path, media_type: str, *, download: bool, filename: str | None) -> None:
        self._serve_bytes(path.read_bytes(), media_type, download=download, filename=filename or path.name)

    def _serve_bytes(
        self,
        data: bytes,
        media_type: str,
        *,
        download: bool,
        filename: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        disposition = "attachment" if download else "inline"
        self.send_header("Content-Disposition", f'{disposition}; filename="{_header_filename(filename)}"')
        if media_type == "text/html" and not filename.endswith(("index.html",)):
            self.send_header("Content-Security-Policy", "sandbox")
        self.end_headers()
        self.wfile.write(data)

    def _event_ingress_authorized(self) -> bool:
        expected = self.settings.event_ingress_token
        if not expected:
            self._error(503, "agent_event_ingress_disabled", "LOWPOLY_AGENT_EVENT_TOKEN is not configured")
            return False
        provided = self.headers.get("Authorization", "")
        if secrets.compare_digest(provided, f"Bearer {expected}"):
            return True
        self._error(401, "unauthorized", "valid Agent event bearer token required")
        return False

    def _json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, code: str, message: str, *, retryable: bool = False) -> None:
        self._json({"error": {"code": code, "message": message, "retryable": retryable}}, status=status)

    def log_message(self, format: str, *args) -> None:
        return


def _is_text_artifact(media_type: str, filename: str) -> bool:
    normalized = media_type.split(";", 1)[0].strip().lower()
    return (
        normalized.startswith("text/")
        or normalized in {"application/json", "application/ld+json", "application/xml"}
        or filename.lower().endswith((".json", ".jsonl", ".txt", ".md", ".csv", ".log", ".xml", ".yaml", ".yml"))
    )


def create_server(settings: AgentSettings, *, host: str = "127.0.0.1", port: int = 8810, service: AgentWorkbenchService | None = None) -> ThreadingHTTPServer:
    active_service = service or AgentWorkbenchService(settings)
    handler = type("ConfiguredWorkbenchHandler", (WorkbenchHandler,), {"settings": settings, "service": active_service})
    server = ThreadingHTTPServer((host, port), handler)
    server.workbench_service = active_service  # type: ignore[attr-defined]
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the portable low-poly Agent engineering workbench.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8810)
    args = parser.parse_args()
    settings = AgentSettings.from_env()
    server = create_server(settings, host=args.host, port=args.port)
    print(f"lowpoly Agent workbench listening on http://{args.host}:{args.port}/ gateway={settings.tool_gateway_url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _parse_disposition(value: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in value.split(";")[1:]:
        if "=" in item:
            key, raw = item.split("=", 1)
            result[key.strip().lower()] = raw.strip().strip('"')
    return result


def _header_filename(value: str) -> str:
    return "".join(character if character.isalnum() or character in {".", "-", "_"} else "_" for character in value)[:160]


if __name__ == "__main__":
    main()
