#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.platform.config import PlatformSettings  # noqa: E402
from src.lowpoly_paper.platform.mcp_server import PapercraftMcpServer  # noqa: E402
from src.lowpoly_paper.platform.service import ToolService  # noqa: E402


class PapercraftMcpHttpServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], settings: PlatformSettings):
        super().__init__(address, PapercraftMcpHttpHandler)
        self.tool_service = ToolService(settings)
        self.mcp = PapercraftMcpServer(self.tool_service)
        self.max_request_bytes = settings.max_request_bytes

    def server_close(self) -> None:
        self.tool_service.close()
        super().server_close()


class PapercraftMcpHttpHandler(BaseHTTPRequestHandler):
    server: PapercraftMcpHttpServer

    def do_GET(self) -> None:
        if self.path == "/healthz":
            self._json({"ok": True, "role": "lowpoly_papercraft_mcp", "transport": "streamable_http"})
            return
        if self.path.split("?", 1)[0] != "/sse":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        endpoint = f"http://{self.headers.get('Host', '127.0.0.1')}/message"
        try:
            self.wfile.write(f"event: endpoint\ndata: {endpoint}\n\n".encode("utf-8"))
            self.wfile.flush()
            while True:
                time.sleep(15)
                self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] not in {"/sse", "/message"}:
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400, "invalid Content-Length")
            return
        if length <= 0 or length > self.server.max_request_bytes:
            self.send_error(413 if length > self.server.max_request_bytes else 400)
            return
        try:
            message = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.send_error(400, "invalid JSON")
            return
        if not isinstance(message, dict):
            self.send_error(400, "JSON-RPC message must be an object")
            return
        response = self.server.mcp.dispatch(message)
        if response is None:
            self.send_response(202)
            self.end_headers()
            return
        self._json(response)

    def _json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> int:
    parser = argparse.ArgumentParser(description="Expose papercraft MCP over local Streamable HTTP.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8792)
    args = parser.parse_args()
    settings = PlatformSettings.from_env()
    server = PapercraftMcpHttpServer((args.host, args.port), settings)
    print(f"lowpoly papercraft MCP listening on http://{args.host}:{args.port}/sse", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
