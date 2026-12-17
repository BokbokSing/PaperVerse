#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


LOCAL_MCP_ENDPOINTS = {
    "agentd": "http://host.docker.internal:9119/sse",
    # The domain MCP surface is now registered by agentd itself.  Keep the
    # compatibility server name, but route it through the same control plane
    # instead of depending on the retired gateway-side port 8792.
    "lowpoly_papercraft": "http://host.docker.internal:9119/sse",
}

ALLOWED_TOOLS = {
    "agentd": {
        "agentd_agent_list",
        "agentd_model_get",
        "agentd_dag_create",
        "agentd_dag_execute",
        "agentd_dag_status",
    },
    "lowpoly_papercraft": {
        "papercraft_list_tools",
        "papercraft_preflight",
        "papercraft_submit_job",
        "papercraft_get_job",
        "papercraft_cancel_job",
        "papercraft_inspect_artifact",
    },
}

TOOLJOB_REQUEST_FIELDS = {
    "schema_version",
    "tool",
    "tool_version",
    "profile",
    "client_request_id",
    "idempotency_key",
    "dag_id",
    "dag_node_id",
    "inputs",
    "parameters",
    "timeout_seconds",
}


def _decode_response(body: bytes, content_type: str) -> dict[str, Any] | None:
    text = body.decode("utf-8", "replace").strip()
    if not text:
        return None
    if "text/event-stream" in content_type:
        payloads = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
        text = payloads[-1] if payloads else text
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("MCP response must be a JSON object")
    return payload


def _forward(endpoint: str, message: dict[str, Any]) -> dict[str, Any] | None:
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(message, separators=(",", ":")).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return _decode_response(response.read(), response.headers.get("Content-Type", ""))
    except urllib.error.HTTPError as exc:
        if exc.code == 202:
            return None
        raise RuntimeError(f"local MCP returned HTTP {exc.code}") from exc


def _filter_tool_list(server: str, response: dict[str, Any] | None) -> dict[str, Any] | None:
    if response is None:
        return None
    result = response.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("tools"), list):
        return response
    allowed = ALLOWED_TOOLS[server]
    result["tools"] = [tool for tool in result["tools"] if isinstance(tool, dict) and tool.get("name") in allowed]
    return response


def _validate_call(server: str, tool: str | None) -> None:
    if tool and tool not in ALLOWED_TOOLS[server]:
        raise ValueError(f"tool {tool!r} is not permitted for MCP server {server!r}")


def _normalize_call_arguments(server: str, tool: str | None, arguments: dict[str, Any]) -> dict[str, Any]:
    if server != "lowpoly_papercraft" or tool != "papercraft_submit_job":
        return arguments
    request = arguments.get("request")
    if isinstance(request, dict):
        request = dict(request)
    else:
        request = dict(arguments)
    legacy_arguments = request.pop("arguments", None)
    if "inputs" not in request and isinstance(legacy_arguments, dict):
        request["inputs"] = legacy_arguments
    request.setdefault("parameters", {})
    request = {key: value for key, value in request.items() if key in TOOLJOB_REQUEST_FIELDS}
    return {"request": request}


def _compact_call_response(server: str, tool: str | None, response: dict[str, Any] | None) -> dict[str, Any] | None:
    if response is None:
        return None
    result = response.get("result")
    if not isinstance(result, dict):
        return response
    content = result.get("content")
    if not isinstance(content, list) or not content or not isinstance(content[0], dict):
        return response
    text = content[0].get("text")
    if not isinstance(text, str):
        return response
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return response
    if not isinstance(payload, dict):
        return response
    if payload.get("error"):
        response["result"] = {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}]
        }
        return response
    if server == "agentd" and tool == "agentd_agent_list":
        payload = {
            "agents": [
                {"name": agent.get("name"), "status": agent.get("status")}
                for agent in payload.get("agents", [])
                if isinstance(agent, dict)
            ]
        }
    elif server == "agentd" and tool == "agentd_model_get":
        environment = payload.get("env_vars") if isinstance(payload.get("env_vars"), dict) else {}
        payload = {
            "model_name": payload.get("model_name"),
            "sandbox": payload.get("sandbox"),
            "base_url": environment.get("ANTHROPIC_BASE_URL"),
            "backend_model": environment.get("ANTHROPIC_MODEL"),
        }
    elif server == "agentd" and tool == "agentd_dag_create":
        payload = {
            "dag_id": payload.get("dag_id"),
            "total_nodes": payload.get("total_nodes", len(payload.get("nodes", []))),
            "nodes": [
                {key: node.get(key) for key in ("id", "agent", "model")}
                for node in payload.get("nodes", [])
                if isinstance(node, dict)
            ],
        }
    elif server == "agentd" and tool == "agentd_dag_execute":
        payload = {
            key: payload.get(key)
            for key in ("dag_id", "status", "total_nodes", "message")
            if key in payload
        }
    elif server == "agentd" and tool == "agentd_dag_status":
        summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
        nodes = summary.get("nodes") if isinstance(summary.get("nodes"), dict) else {}
        compact_nodes = {}
        for node_id, node in nodes.items():
            if not isinstance(node, dict):
                continue
            compact = {key: node.get(key) for key in ("status", "agent", "model", "attempts", "error")}
            if not payload.get("is_running"):
                compact["output"] = node.get("output")
            compact_nodes[node_id] = compact
        payload = {
            "dag_id": payload.get("dag_id"),
            "is_running": payload.get("is_running"),
            "summary": {
                key: summary.get(key)
                for key in ("wave", "total", "completed", "failed", "pending", "running")
            },
            "nodes": compact_nodes,
        }
    elif server == "lowpoly_papercraft" and tool == "papercraft_list_tools":
        payload = {
            "schema_version": payload.get("schema_version"),
            "profile": payload.get("profile"),
            "toolset_sha256": payload.get("toolset_sha256"),
            "tools": [
                {
                    key: spec.get(key)
                    for key in (
                        "name",
                        "version",
                        "available",
                        "provider_id",
                        "input_schema",
                        "parameter_schema",
                        "diagnostics",
                    )
                }
                for spec in payload.get("tools", [])
                if isinstance(spec, dict)
            ],
        }
    # MCP servers often duplicate the same object in structuredContent. The
    # terminal bridge needs one canonical JSON copy only.
    response["result"] = {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}]
    }
    return response


def main() -> int:
    parser = argparse.ArgumentParser(description="Bridge Hermes stdio MCP to one allowlisted host-local MCP endpoint.")
    parser.add_argument("server", choices=sorted(LOCAL_MCP_ENDPOINTS))
    parser.add_argument("--list", action="store_true", help="List tools once and exit.")
    parser.add_argument("--call", help="Call one tool once and exit.")
    parser.add_argument("--arguments-json", default="{}", help="JSON object passed to --call.")
    parser.add_argument("--arguments-file", help="Path to a JSON object passed to --call (for large local DAG payloads).")
    args = parser.parse_args()
    endpoint = LOCAL_MCP_ENDPOINTS[args.server]
    if args.list or args.call:
        _validate_call(args.server, args.call)
        if args.arguments_file:
            arguments_path = Path(args.arguments_file).resolve()
            if arguments_path.parent not in {Path("/tmp"), Path("/sandbox")}:
                raise SystemExit("--arguments-file must be directly under /tmp or /sandbox")
            arguments = json.loads(arguments_path.read_text(encoding="utf-8"))
        else:
            arguments = json.loads(args.arguments_json)
        if not isinstance(arguments, dict):
            raise SystemExit("--arguments-json must contain a JSON object")
        arguments = _normalize_call_arguments(args.server, args.call, arguments)
        message = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call" if args.call else "tools/list",
            "params": {"name": args.call, "arguments": arguments} if args.call else {},
        }
        response = _forward(endpoint, message)
        if args.list:
            response = _filter_tool_list(args.server, response)
        else:
            response = _compact_call_response(args.server, args.call, response)
        if response is not None:
            print(json.dumps(response, ensure_ascii=False, separators=(",", ":")))
        return 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        message: dict[str, Any] | None = None
        try:
            decoded = json.loads(line)
            if not isinstance(decoded, dict):
                raise ValueError("MCP message must be a JSON object")
            message = decoded
            method = str(message.get("method") or "")
            params = message.get("params") or {}
            if method == "tools/call":
                if not isinstance(params, dict):
                    raise ValueError("MCP tools/call params must be an object")
                _validate_call(args.server, str(params.get("name") or ""))
                arguments = params.get("arguments")
                if not isinstance(arguments, dict):
                    raise ValueError("MCP tools/call arguments must be an object")
                params["arguments"] = _normalize_call_arguments(
                    args.server,
                    str(params.get("name") or ""),
                    arguments,
                )
            response = _forward(endpoint, message)
            if method == "tools/list":
                response = _filter_tool_list(args.server, response)
            elif method == "tools/call":
                response = _compact_call_response(args.server, str(params.get("name") or ""), response)
            if response is not None:
                print(json.dumps(response, ensure_ascii=False, separators=(",", ":")), flush=True)
        except Exception as exc:
            error = {
                "jsonrpc": "2.0",
                "id": message.get("id") if message else None,
                "error": {"code": -32603, "message": f"local MCP proxy failure: {exc}"},
            }
            print(json.dumps(error, ensure_ascii=False, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
