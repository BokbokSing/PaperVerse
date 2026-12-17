from __future__ import annotations

import json
import sys
import time
import uuid
from typing import Any, TextIO

from .config import PlatformSettings
from .service import ToolService


PROTOCOL_VERSION = "2024-11-05"


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": properties, "required": required or [], "additionalProperties": False},
    }


JOB_REQUEST_SCHEMA = {
    "type": "object",
    "description": "Complete ToolJob request. Every required field must be present even when inputs or parameters are empty.",
    "properties": {
        "schema_version": {"type": "string", "const": "1.0"},
        "tool": {"type": "string", "minLength": 1, "description": "Exact live tool name returned by papercraft_list_tools."},
        "tool_version": {"type": "string", "minLength": 1, "description": "Exact live version returned for the selected tool."},
        "client_request_id": {"type": "string", "minLength": 1, "description": "Unique stable ID for this submission."},
        "idempotency_key": {"type": "string", "minLength": 1},
        "inputs": {"type": "object", "description": "Tool input artifact paths and references.", "additionalProperties": True},
        "parameters": {"type": "object", "description": "Tool-specific options; use an empty object when no options are needed.", "additionalProperties": True},
    },
    "required": ["schema_version", "tool", "tool_version", "client_request_id", "inputs", "parameters"],
    "additionalProperties": False,
}


MCP_TOOLS = [
    _tool("papercraft_list_tools", "List versioned papercraft domain tools and active-profile availability.", {}),
    _tool("papercraft_preflight", "Run a real asynchronous platform preflight and return its terminal job.", {}),
    _tool(
        "papercraft_submit_job",
        "Submit one real domain ToolJob. Pass the complete request object exactly as specified; unavailable tools fail diagnostically and never create sample output.",
        {"request": JOB_REQUEST_SCHEMA},
        ["request"],
    ),
    _tool(
        "papercraft_get_job",
        "Read an asynchronous domain job, optionally waiting server-side for a terminal update to conserve Agent tool calls.",
        {
            "job_id": {"type": "string"},
            "wait_seconds": {
                "type": "number",
                "minimum": 0,
                "maximum": 45,
                "default": 0,
                "description": "Bounded long-poll duration. A deadline returns the current nonterminal job without error.",
            },
        },
        ["job_id"],
    ),
    _tool("papercraft_cancel_job", "Request cancellation of a queued or running domain job.", {"job_id": {"type": "string"}}, ["job_id"]),
    _tool("papercraft_inspect_artifact", "Inspect and hash an allowlisted local artifact.", {"path": {"type": "string"}}, ["path"]),
]


class PapercraftMcpServer:
    def __init__(self, service: ToolService):
        self.service = service

    def dispatch(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        request_id = message.get("id")
        if request_id is None:
            return None
        try:
            if method == "initialize":
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "lowpoly-papercraft-domain", "version": "1.0.0"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": MCP_TOOLS}
            elif method == "tools/call":
                params = message.get("params", {})
                result = self._call_tool(params.get("name", ""), params.get("arguments", {}))
            else:
                return self._error(request_id, -32601, f"method not found: {method}")
            return {"jsonrpc": "2.0", "id": request_id, "result": result}
        except Exception as exc:
            return self._error(request_id, -32000, str(exc))

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "papercraft_list_tools":
            payload = {
                **self.service.capabilities(),
                "mcp_server": "lowpoly_papercraft",
                "mcp_control_tools": [item["name"] for item in MCP_TOOLS],
            }
        elif name == "papercraft_preflight":
            request = {
                "schema_version": "1.0",
                "tool": "system.preflight",
                "tool_version": "1.0.0",
                "client_request_id": f"hermes-{uuid.uuid4().hex[:12]}",
                "inputs": {},
                "parameters": {},
            }
            payload = self.service.wait(self.service.submit(request)["job_id"], timeout=60)
        elif name == "papercraft_submit_job":
            payload = self.service.submit(arguments["request"])
        elif name == "papercraft_get_job":
            wait_seconds = min(45.0, max(0.0, float(arguments.get("wait_seconds") or 0.0)))
            deadline = time.monotonic() + wait_seconds
            while True:
                payload = self.service.get(arguments["job_id"])
                if payload is None:
                    raise ValueError("job not found")
                if payload.get("status") in {"succeeded", "failed", "cancelled"}:
                    break
                if time.monotonic() >= deadline:
                    payload = {**payload, "long_poll_deadline_reached": bool(wait_seconds)}
                    break
                time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))
        elif name == "papercraft_cancel_job":
            payload = self.service.cancel(arguments["job_id"])
            if payload is None:
                raise ValueError("job not found")
        elif name == "papercraft_inspect_artifact":
            request = {
                "schema_version": "1.0",
                "tool": "artifact.inspect",
                "tool_version": "1.0.0",
                "client_request_id": f"hermes-{uuid.uuid4().hex[:12]}",
                "inputs": {"path": arguments["path"]},
                "parameters": {},
            }
            payload = self.service.wait(self.service.submit(request)["job_id"], timeout=60)
        else:
            raise ValueError(f"unknown MCP tool: {name}")
        if isinstance(payload, dict) and payload.get("remote_job_id"):
            payload = {**payload, "gateway_job_id": payload["remote_job_id"]}
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        return {"content": [{"type": "text", "text": text}], "structuredContent": payload, "isError": False}

    @staticmethod
    def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}

    def serve(self, input_stream: TextIO = sys.stdin, output_stream: TextIO = sys.stdout) -> None:
        for line in input_stream:
            if not line.strip():
                continue
            try:
                response = self.dispatch(json.loads(line))
            except json.JSONDecodeError as exc:
                response = self._error(None, -32700, str(exc))
            if response is not None:
                output_stream.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n")
                output_stream.flush()


def self_test(settings: PlatformSettings) -> dict[str, Any]:
    service = ToolService(settings)
    try:
        server = PapercraftMcpServer(service)
        initialized = server.dispatch({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        listed = server.dispatch({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        preflight = server.dispatch({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "papercraft_preflight", "arguments": {}}})
        preflight_status = (
            preflight["result"]["structuredContent"].get("status")
            if preflight and "result" in preflight
            else "failed"
        )
        return {
            "ok": bool(initialized and listed and preflight_status == "succeeded"),
            "protocol_version": initialized["result"]["protocolVersion"] if initialized else None,
            "tool_count": len(listed["result"]["tools"]) if listed else 0,
            "preflight_status": preflight_status,
        }
    finally:
        service.close()
