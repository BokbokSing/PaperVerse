#!/usr/bin/env python3
"""agentd MCP Server over SSE (Server-Sent Events) — for remote Hermes connections.
Run: python3 ~/.agentd/mcp-http-server.py --port 9119
"""
import sys, json, asyncio, os, importlib.util, time, uuid
from pathlib import Path
sys.path.insert(0, os.path.expanduser('~/.agentd'))
from agentd_core import AgentdDB

from aiohttp import web

routes = web.RouteTableDef()
db = AgentdDB()
db.open()


def load_mcp_server():
    """Load the stdio MCP implementation once so state survives HTTP requests."""
    path = os.path.expanduser('~/.agentd/mcp-server.py')
    spec = importlib.util.spec_from_file_location('agentd_mcp_server', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mcp_server = load_mcp_server()
server = mcp_server.AgentdServer()


def _papercraft_tool(name, description, properties=None, required=None):
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties or {},
            "required": required or [],
            "additionalProperties": False,
        },
    }


PAPERCRAFT_MCP_TOOLS = [
    _papercraft_tool("papercraft_list_tools", "List live versioned domain tools owned by agentd."),
    _papercraft_tool("papercraft_preflight", "Run the real platform preflight as an agentd ToolJob."),
    _papercraft_tool("papercraft_submit_job", "Submit an idempotent domain ToolJob through agentd.", {"request": {"type": "object", "additionalProperties": True}}, ["request"]),
    _papercraft_tool("papercraft_get_job", "Read or bounded-long-poll an agentd ToolJob.", {"job_id": {"type": "string"}, "wait_seconds": {"type": "number", "minimum": 0, "maximum": 45, "default": 0}}, ["job_id"]),
    _papercraft_tool("papercraft_cancel_job", "Cancel an agentd ToolJob.", {"job_id": {"type": "string"}}, ["job_id"]),
    _papercraft_tool("papercraft_inspect_artifact", "Inspect and hash an allowlisted artifact through agentd.", {"path": {"type": "string"}}, ["path"]),
]


def _papercraft_result(payload):
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    return {"content": [{"type": "text", "text": text}], "structuredContent": payload, "isError": False}


def _compact_tool_job(payload):
    """Keep the MCP view actionable without replaying large provider records."""
    keys = (
        "schema_version", "job_id", "idempotency_key", "dag_id", "dag_node_id",
        "provider_id", "remote_job_id", "tool", "tool_version", "profile",
        "status", "progress", "progress_detail", "created_at", "updated_at", "started_at",
        "finished_at", "error", "long_poll_deadline_reached",
    )
    compact = {key: payload.get(key) for key in keys if key in payload}
    artifacts = [
        {
            key: artifact.get(key)
            for key in (
                "schema_version", "artifact_id", "name", "kind", "uri",
                "media_type", "sha256", "size_bytes", "tool_job_id", "provider_id",
            )
            if key in artifact
        }
        for artifact in payload.get("artifacts", [])
        if isinstance(artifact, dict)
    ]
    selected = _select_agent_artifacts(str(payload.get("tool") or ""), artifacts)
    compact["artifacts"] = selected
    compact["artifact_count"] = len(artifacts)
    compact["artifacts_omitted"] = max(0, len(artifacts) - len(selected))
    return compact


def _select_agent_artifacts(tool, artifacts):
    """Expose only dependency and deliverable refs needed by the coordinator."""
    suffixes = {
        "media.prepare_views": ("hunyuan_mv_input_manifest.json",),
        "media.prepare_text_views": ("hunyuan_mv_input_manifest.json",),
        "shape.hunyuan3d_2mv": ("hunyuan3d_2mv_shape.glb",),
        "segment.p3sam": ("part_segments.json",),
        "segment.partfield": (
            "partfield_normalized_mesh.ply",
            "partfield_labels.npy",
            "partfield_part_segments.json",
        ),
        "abstract.partfield_mc": (
            "partfield_mc_abstract_mesh.obj",
            "partfield_mc_abstract_mesh.glb",
            "partfield_mc_parts.json",
        ),
        "abstract.plan": ("primitive_graph_assembled.json", "recipe.json", "semantic_parts.json"),
        "abstract.build": ("abstract_mesh.obj", "abstract_mesh.glb", "abstract_mesh_quality.json"),
        "connector.solve": ("connector_plan.json",),
        "papercraft.cutplan": ("cut_plan.json", "tab_geometry_report.json"),
        "papercraft.unfold": ("layout.pdf", "layout.svg", "layout.dxf", "unfold_report.json"),
        "manual.compile": ("assembly_plan.json", "assembly_guide.html", "assembly_guide.svg"),
        "texture.hunyuan3d_paint": (
            "textured_abstract_mesh.glb",
            "hunyuan_official_paint_textured.glb",
            "hunyuan_official_paint_quality_gate.json",
        ),
        "quality.review": ("quality_report.json", "quality_optimization_plan.json"),
        "product.package": ("papercraft_product.zip", "product_package_manifest.json"),
    }.get(tool)
    if not suffixes:
        return artifacts
    selected = [
        artifact for artifact in artifacts
        if any(str(artifact.get("name") or "").endswith(suffix) for suffix in suffixes)
    ]
    # Fail visibly if a provider changes its dependency artifact contract.
    return selected or artifacts


def _wait_tool_job(job_id, wait_seconds):
    deadline = time.monotonic() + min(45.0, max(0.0, float(wait_seconds or 0.0)))
    while True:
        payload = server.domain_jobs.status(job_id, refresh=True)
        if payload.get("status") in {"succeeded", "failed", "cancelled", "timed_out"}:
            return payload
        if time.monotonic() >= deadline:
            return {**payload, "long_poll_deadline_reached": bool(wait_seconds)}
        time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))


def call_papercraft_tool(name, arguments):
    if name == "papercraft_list_tools":
        payload = {**enriched_capabilities(), "mcp_server": "lowpoly_papercraft", "mcp_control_tools": [item["name"] for item in PAPERCRAFT_MCP_TOOLS]}
    elif name == "papercraft_preflight":
        nonce = uuid.uuid4().hex
        payload = server.domain_jobs.submit({"schema_version": "1.0", "tool": "system.preflight", "tool_version": "1.0.0", "client_request_id": f"hermes-{nonce[:12]}", "idempotency_key": f"hermes-preflight-{nonce}", "inputs": {}, "parameters": {}})
        payload = _compact_tool_job(_wait_tool_job(payload["job_id"], 45))
    elif name == "papercraft_submit_job":
        request = dict(arguments["request"])
        request.setdefault("idempotency_key", request.get("client_request_id") or f"hermes-{uuid.uuid4().hex}")
        payload = _compact_tool_job(server.domain_jobs.submit(request))
    elif name == "papercraft_get_job":
        payload = _compact_tool_job(_wait_tool_job(arguments["job_id"], arguments.get("wait_seconds", 0)))
    elif name == "papercraft_cancel_job":
        payload = _compact_tool_job(server.domain_jobs.cancel(arguments["job_id"]))
    elif name == "papercraft_inspect_artifact":
        nonce = uuid.uuid4().hex
        payload = server.domain_jobs.submit({"schema_version": "1.0", "tool": "artifact.inspect", "tool_version": "1.0.0", "client_request_id": f"hermes-{nonce[:12]}", "idempotency_key": f"hermes-inspect-{nonce}", "inputs": {"path": arguments["path"]}, "parameters": {}})
        payload = _compact_tool_job(_wait_tool_job(payload["job_id"], 45))
    else:
        raise ValueError(f"unknown papercraft MCP tool: {name}")
    return _papercraft_result(payload)


def require_domain_auth(request):
    token = os.environ.get("AGENTD_DOMAIN_TOKEN", "")
    if token and request.headers.get("Authorization", "") != f"Bearer {token}":
        raise web.HTTPUnauthorized(text=json.dumps({"error": {"code": "unauthorized", "message": "invalid agentd domain token", "retryable": False}}), content_type="application/json")


def domain_error(exc, *, status=400):
    return web.json_response(
        {"error": {"code": "agentd_domain_error", "message": str(exc), "retryable": False}},
        status=status,
    )


def enriched_capabilities():
    payload = server.domain_jobs.capabilities(probe=True)
    catalog_path = Path(os.environ.get("LOWPOLY_TOOL_CATALOG", ""))
    if catalog_path.is_file():
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        contracts = {(item.get("name"), str(item.get("version") or "1.0.0")): item for item in catalog.get("tools", [])}
        payload["tools"] = [
            {**contracts.get((item.get("name"), str(item.get("version") or "1.0.0")), {}), **item}
            for item in payload["tools"]
        ]
    payload["service"] = "agentd-domain-control-plane"
    return payload


@routes.get("/healthz")
async def domain_health(request):
    require_domain_auth(request)
    return web.json_response({"ok": True, "service": "agentd-domain-control-plane"})


@routes.get("/v1/capabilities")
async def domain_capabilities(request):
    require_domain_auth(request)
    try:
        return web.json_response(enriched_capabilities())
    except Exception as exc:
        return domain_error(exc, status=503)


@routes.post("/v1/jobs")
async def domain_submit(request):
    require_domain_auth(request)
    try:
        payload = await request.json()
        payload.setdefault("dag_id", str(payload.get("client_request_id") or ""))
        return web.json_response(server.domain_jobs.submit(payload), status=202)
    except Exception as exc:
        return domain_error(exc)


@routes.post("/v1/dags")
async def domain_dag_submit(request):
    require_domain_auth(request)
    try:
        return web.json_response(server.domain_jobs.submit_dag(await request.json()), status=202)
    except Exception as exc:
        return domain_error(exc)


@routes.get("/v1/dags/{dag_id}")
async def domain_dag_status(request):
    require_domain_auth(request)
    try:
        return web.json_response(server.domain_jobs.dag_status(request.match_info["dag_id"], refresh=True))
    except Exception as exc:
        return domain_error(exc, status=404 if "not found" in str(exc).lower() else 400)


@routes.post("/v1/dags/{dag_id}/cancel")
async def domain_dag_cancel(request):
    require_domain_auth(request)
    try:
        return web.json_response(server.domain_jobs.cancel_dag(request.match_info["dag_id"]), status=202)
    except Exception as exc:
        return domain_error(exc, status=404 if "not found" in str(exc).lower() else 400)


@routes.get("/v1/jobs")
async def domain_jobs(request):
    require_domain_auth(request)
    try:
        return web.json_response(server.domain_jobs.list_jobs(
            client_request_id_prefix=request.query.get("client_request_id_prefix"),
            limit=int(request.query.get("limit", "100")),
        ))
    except Exception as exc:
        return domain_error(exc)


@routes.get("/v1/runs/{run_id}/jobs")
async def domain_run_jobs(request):
    require_domain_auth(request)
    try:
        return web.json_response(server.domain_jobs.list_jobs(
            dag_id=request.match_info["run_id"], limit=int(request.query.get("limit", "100")),
        ))
    except Exception as exc:
        return domain_error(exc)


@routes.get("/v1/jobs/{job_id}")
async def domain_job(request):
    require_domain_auth(request)
    try:
        return web.json_response(server.domain_jobs.status(request.match_info["job_id"], refresh=True))
    except Exception as exc:
        return domain_error(exc, status=404 if "not found" in str(exc).lower() else 400)


@routes.post("/v1/jobs/{job_id}/cancel")
async def domain_cancel(request):
    require_domain_auth(request)
    try:
        return web.json_response(server.domain_jobs.cancel(request.match_info["job_id"]))
    except Exception as exc:
        return domain_error(exc)


@routes.get("/v1/artifacts/{artifact_id}")
async def domain_artifact(request):
    require_domain_auth(request)
    try:
        return web.json_response(server.domain_jobs.artifact(request.match_info["artifact_id"]))
    except Exception as exc:
        return domain_error(exc, status=404)


@routes.get("/v1/artifact-retention")
async def domain_artifact_retention(request):
    require_domain_auth(request)
    try:
        return web.json_response(server.domain_jobs.retention_report())
    except Exception as exc:
        return domain_error(exc)


@routes.post("/v1/artifacts/{artifact_id}/hold")
async def domain_artifact_hold(request):
    require_domain_auth(request)
    try:
        payload = await request.json()
        return web.json_response(server.domain_jobs.hold_artifact(
            request.match_info["artifact_id"], str(payload.get("reason") or "manual legal hold")
        ))
    except Exception as exc:
        return domain_error(exc)


@routes.post("/v1/runs/{run_id}/artifacts/hold")
async def domain_run_artifact_hold(request):
    require_domain_auth(request)
    try:
        payload = await request.json()
        return web.json_response(server.domain_jobs.hold_run_artifacts(
            request.match_info["run_id"], str(payload.get("reason") or "approved release")
        ))
    except Exception as exc:
        return domain_error(exc)


@routes.post("/v1/artifact-cleanup/mark")
async def domain_artifact_cleanup_mark(request):
    require_domain_auth(request)
    try:
        payload = await request.json()
        return web.json_response(server.domain_jobs.mark_expired_artifacts(
            grace_seconds=float(payload.get("grace_seconds") or 7 * 86400)
        ))
    except Exception as exc:
        return domain_error(exc)


@routes.post("/v1/artifact-cleanup/sweep")
async def domain_artifact_cleanup_sweep(request):
    require_domain_auth(request)
    try:
        payload = await request.json()
        return web.json_response(server.domain_jobs.sweep_artifacts(dry_run=payload.get("dry_run") is not False))
    except Exception as exc:
        return domain_error(exc)


@routes.get("/v1/artifact-cleanup")
async def domain_artifact_cleanup_report(request):
    require_domain_auth(request)
    try:
        return web.json_response(server.domain_jobs.cleanup_report())
    except Exception as exc:
        return domain_error(exc)


@routes.get("/v1/artifacts/{artifact_id}/content")
async def domain_artifact_content(request):
    require_domain_auth(request)
    try:
        max_bytes = request.query.get("max_bytes")
        data, media_type, truncated = server.domain_jobs.artifact_content(
            request.match_info["artifact_id"], int(max_bytes) if max_bytes else None,
        )
        return web.Response(body=data, content_type=media_type, headers={"X-Content-Truncated": "true" if truncated else "false"})
    except Exception as exc:
        return domain_error(exc, status=404)

@routes.get("/sse")
async def sse_endpoint(request):
    """SSE endpoint — Hermes connects here."""
    resp = web.StreamResponse()
    resp.headers['Content-Type'] = 'text/event-stream'
    resp.headers['Cache-Control'] = 'no-cache'
    resp.headers['X-Accel-Buffering'] = 'no'
    await resp.prepare(request)
    
    # Send endpoint event with the message URL
    msg_url = f"http://{request.host}/message?session_id=agentd-session"
    await resp.write(f"event: endpoint\ndata: {msg_url}\n\n".encode())
    
    # Keep-alive
    while True:
        await asyncio.sleep(30)
        await resp.write(b": ping\n\n")
    
    return resp

async def handle_jsonrpc(request):
    """Handle one MCP JSON-RPC request over plain or streamable HTTP."""
    body = await request.json()
    method = body.get("method", "")
    req_id = body.get("id")
    params = body.get("params", {})
    
    result = None
    if method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {"listChanged": True}},
            "serverInfo": {"name": "agentd", "version": "0.3.0"}
        }
    elif method == "tools/list":
        tools = mcp_server.ALL_TOOLS + server._build_dynamic_tool_schemas() + PAPERCRAFT_MCP_TOOLS
        result = {"tools": tools}
    elif method == "tools/call":
        if params.get("name") in {item["name"] for item in PAPERCRAFT_MCP_TOOLS}:
            result = call_papercraft_tool(params["name"], params.get("arguments") or {})
        else:
            resp = server.handle_request({"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": params})
            result = resp.get("result", {})
    elif method == "ping":
        # MCP ping responses must carry an object result.  Returning JSON null
        # makes the current Python MCP client reject the keepalive response and
        # unnecessarily reconnect both local servers every 30 seconds.
        result = {}
    elif method == "notifications/initialized":
        return web.Response(status=202)  # No response for notifications
    else:
        return web.json_response(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        )
    
    resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
    return web.json_response(resp)


@routes.post("/message")
async def message_endpoint(request):
    """Legacy SSE message endpoint."""
    return await handle_jsonrpc(request)


@routes.post("/sse")
async def streamable_http_endpoint(request):
    """Streamable HTTP compatibility endpoint used by current Hermes clients."""
    return await handle_jsonrpc(request)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=9119)
    args = p.parse_args()
    
    app = web.Application()
    app.add_routes(routes)
    print(f"agentd MCP SSE server on http://0.0.0.0:{args.port}")
    web.run_app(app, host="0.0.0.0", port=args.port)
