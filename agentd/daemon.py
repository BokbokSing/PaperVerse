#!/usr/bin/env python3
"""agentd Daemon — persistent HTTP + WebSocket server.

Run: agentd serve
  or: python3 ~/.agentd/daemon.py

HTTP API:
  POST /api/dag/create          — create DAG from task list
  POST /api/dag/execute/{id}    — execute DAG
  GET  /api/dag/status/{id}     — check progress
  POST /api/dag/from-plan       — parse plan → DAG
  GET  /api/agents              — list agents
  POST /api/agents/register     — register agent
  POST /api/agents/discover     — auto-discover agents on PATH
  GET  /api/memory/search       — search memories
  POST /api/memory/add          — add memory
  GET  /api/sessions            — list sessions
  GET  /api/subagents           — list subagents
  GET  /api/plugins             — list plugins
  GET  /api/skills              — list skills
  GET  /api/context             — get full context block

WebSocket:
  ws://localhost:9118/ws        — live DAG progress events
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add agentd to path
AGENTD_HOME = Path.home() / ".agentd"
sys.path.insert(0, str(AGENTD_HOME))

from agentd_core import (
    AgentdDB, ensure_home,
    memory_add, memory_search, session_list, session_group,
    identity_read, identity_write, preferences_read, preferences_write,
    skill_list, skill_register, skill_load,
    plugin_list, plugin_install, plugin_remove,
    subagent_list, subagent_define, subagent_get,
    agent_list, agent_register, agent_capabilities, agent_heartbeat,
)
import dag_engine

# Try imports, fall back gracefully
try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
    from fastapi.responses import JSONResponse
    import uvicorn
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False
    print("Warning: fastapi/uvicorn not installed. HTTP server disabled.")
    print("Install: pip install fastapi uvicorn")

logger = logging.getLogger(__name__)

# ── Global state ───────────────────────────────────────────────────

db = AgentdDB()
_dags: Dict[str, Any] = {}          # dag_id → DAGState
_ws_clients: List[WebSocket] = []    # connected WebSocket clients
_executor_pool: Dict[str, asyncio.Task] = {}  # dag_id → running task


async def ws_broadcast(event: Dict[str, Any]) -> None:
    """Send event to all connected WebSocket clients."""
    dead = []
    for ws in _ws_clients:
        try:
            await ws.send_json(event)
        except Exception:
            dead.append(ws)
    for ws in dead:
        _ws_clients.remove(ws)


# ── Agent discovery ────────────────────────────────────────────────

AGENT_SIGNATURES = {
    "claude-code": {
        "binary": "claude",
        "version_flag": ["--version"],
        "display_name": "Claude Code",
        "standard_tools": ["io/read", "io/write", "io/edit", "shell/exec",
                          "search/grep", "search/files", "web/fetch", "web/search", "agent/run"],
        "models_supported": ["opus", "sonnet", "haiku", "fable"],
    },
    "codex": {
        "binary": "codex",
        "version_flag": ["--version"],
        "display_name": "Codex CLI",
        "standard_tools": ["io/read", "io/write", "io/edit", "shell/exec",
                          "search/grep", "search/files", "web/fetch", "web/search"],
        "models_supported": ["sonnet", "haiku"],
    },
    "hermes": {
        "binary": "hermes",
        "version_flag": ["--version"],
        "display_name": "Hermes Agent",
        "standard_tools": ["io/read", "io/write", "io/edit", "io/list",
                          "shell/exec", "search/files", "search/grep",
                          "web/fetch", "web/search", "agent/run",
                          "agent/poll", "agent/cancel",
                          "memory/add", "memory/search"],
        "models_supported": ["step-3.7-flash", "claude-sonnet-4", "claude-opus-4"],
    },
    "opencode": {
        "binary": "opencode",
        "version_flag": ["--version"],
        "display_name": "OpenCode CLI",
        "standard_tools": ["io/read", "io/write", "edit", "bash", "glob", "grep"],
        "models_supported": ["sonnet", "opus"],
    },
}


def discover_agents() -> Dict[str, Dict[str, Any]]:
    """Scan PATH for known agent binaries. Return {name: info} for found agents."""
    found = {}
    for name, sig in AGENT_SIGNATURES.items():
        path = shutil.which(sig["binary"])
        if not path:
            continue

        version = "unknown"
        try:
            result = subprocess.run([path] + sig["version_flag"],
                                    capture_output=True, text=True, timeout=10)
            version = result.stdout.strip().split("\n")[0][:100] if result.stdout else "unknown"
        except Exception:
            pass

        found[name] = {
            "name": name,
            "display_name": sig["display_name"],
            "binary_path": path,
            "version": version,
            "standard_tools": sig["standard_tools"],
            "models_supported": sig["models_supported"],
        }

        # Register in database
        try:
            agent_register(db, name, sig["display_name"],
                          standard_tools=sig["standard_tools"],
                          models_supported=sig["models_supported"],
                          version=version)
        except Exception:
            pass

    return found


# ── DAG execution (runs in background asyncio task) ────────────────

async def execute_dag_background(dag_id: str, nodes: List[dag_engine.DAGNode]) -> Dict[str, Any]:
    """Execute DAG in background, broadcasting progress via WebSocket."""

    async def on_progress(state: dag_engine.DAGState):
        summary = state.summary()
        await ws_broadcast({
            "type": "dag_progress",
            "dag_id": dag_id,
            "summary": summary,
        })

    # Run DAG execution in thread pool (it uses subprocess which is synchronous)
    loop = asyncio.get_event_loop()
    try:
        state = await loop.run_in_executor(
            None,
            lambda: dag_engine.execute_dag(nodes, group_id=dag_id)
        )
    except Exception as exc:
        logger.exception("DAG execution failed: %s", dag_id)
        await ws_broadcast({
            "type": "dag_error",
            "dag_id": dag_id,
            "error": str(exc),
        })
        return {"dag_id": dag_id, "status": "error", "error": str(exc)}

    _dags[dag_id] = state
    # Clean up task from pool after completion
    _executor_pool.pop(dag_id, None)
    summary = state.summary()

    await ws_broadcast({
        "type": "dag_complete",
        "dag_id": dag_id,
        "summary": summary,
        "results": {
            nid: {"status": n.status, "error": n.error}
            for nid, n in state.nodes.items()
        },
    })

    # Persist sessions
    for n in state.nodes.values():
        try:
            db.execute(
                "INSERT OR REPLACE INTO sessions (id, agent, model, status, group_id) VALUES (?, ?, ?, ?, ?)",
                (f"{dag_id}/{n.id}", n.agent, n.model, n.status, dag_id),
            )
            db.commit()
        except Exception:
            pass

    return {"dag_id": dag_id, "status": "complete", "summary": summary}


# ── FastAPI app ────────────────────────────────────────────────────

if HAS_FASTAPI:
    app = FastAPI(title="agentd", version="0.2.0",
                  description="Unified cross-agent context layer")

    @app.on_event("startup")
    async def startup():
        ensure_home()
        db.open()
        # Auto-discover agents
        found = discover_agents()
        logger.info("agentd daemon started, found %d agents: %s",
                     len(found), list(found.keys()))

    @app.on_event("shutdown")
    async def shutdown():
        db.close()

    # ── DAG endpoints ──────────────────────────────────────────

    @app.post("/api/dag/create")
    async def api_dag_create(req: Dict[str, Any]):
        dag_id = req["dag_id"]
        tasks = req["tasks"]
        workdir = req.get("workdir", ".")

        nodes = []
        for t in tasks:
            nodes.append(dag_engine.DAGNode(
                id=t["id"], description=t["description"],
                agent=t.get("agent", "claude-code"), model=t.get("model", "sonnet"),
                persona=t.get("persona"), depends_on=t.get("depends_on", []),
                workdir=workdir,
                max_turns=t.get("max_turns", 50), max_retries=t.get("max_retries", 1),
                condition=t.get("condition"), on_success=t.get("on_success"),
                on_failure=t.get("on_failure"), loop_back_to=t.get("loop_back_to"),
                max_iterations=t.get("max_iterations", 3),
                require_approval=t.get("require_approval", False),
                compensate=t.get("compensate"), estimated_cost_usd=t.get("estimated_cost_usd", 0.0),
                output_schema=t.get("output_schema"), expand_tasks=t.get("expand_tasks"),
            ))

        # Validate
        node_ids = {n.id for n in nodes}
        for n in nodes:
            for dep in n.depends_on:
                if dep not in node_ids:
                    raise HTTPException(400, f"Node '{n.id}' depends on unknown '{dep}'")

        return {"dag_id": dag_id, "total_nodes": len(nodes),
                "nodes": [{"id": n.id, "description": n.description,
                           "agent": n.agent, "model": n.model,
                           "depends_on": n.depends_on} for n in nodes]}

    @app.post("/api/dag/execute/{dag_id}")
    async def api_dag_execute(dag_id: str, req: Dict[str, Any]):
        """Execute a DAG. Runs in background, progress via WebSocket."""
        tasks = req["tasks"]
        workdir = req.get("workdir", ".")

        nodes = []
        for t in tasks:
            nodes.append(dag_engine.DAGNode(
                id=t["id"], description=t["description"],
                agent=t.get("agent", "claude-code"), model=t.get("model", "sonnet"),
                persona=t.get("persona"), depends_on=t.get("depends_on", []),
                workdir=workdir,
                max_turns=t.get("max_turns", 50), max_retries=t.get("max_retries", 1),
                condition=t.get("condition"), on_success=t.get("on_success"),
                on_failure=t.get("on_failure"), loop_back_to=t.get("loop_back_to"),
                max_iterations=t.get("max_iterations", 3),
                require_approval=t.get("require_approval", False),
                compensate=t.get("compensate"), estimated_cost_usd=t.get("estimated_cost_usd", 0.0),
                output_schema=t.get("output_schema"), expand_tasks=t.get("expand_tasks"),
            ))

        if dag_id in _executor_pool:
            raise HTTPException(409, f"DAG '{dag_id}' is already executing")

        task = asyncio.create_task(execute_dag_background(dag_id, nodes))
        _executor_pool[dag_id] = task
        return {"dag_id": dag_id, "status": "started"}

    @app.get("/api/dag/status/{dag_id}")
    async def api_dag_status(dag_id: str):
        state = _dags.get(dag_id)
        if state:
            return {"dag_id": dag_id, "summary": state.summary()}
        raise HTTPException(404, f"DAG '{dag_id}' not found")

    @app.post("/api/dag/from-plan")
    async def api_dag_from_plan(req: Dict[str, Any]):
        dag_id = req["dag_id"]
        plan = req["plan"]
        nodes = dag_engine.dag_from_plan(
            plan, agent=req.get("default_agent", "claude-code"),
            model=req.get("default_model", "sonnet"),
        )
        if not nodes:
            raise HTTPException(400, "No valid tasks parsed from plan")
        return {"dag_id": dag_id, "total_nodes": len(nodes),
                "nodes": [{"id": n.id, "description": n.description,
                           "agent": n.agent, "model": n.model,
                           "depends_on": n.depends_on} for n in nodes]}

    # ── Agent endpoints ─────────────────────────────────────────

    @app.get("/api/agents")
    async def api_agent_list():
        return {"agents": agent_list(db)}

    @app.post("/api/agents/register")
    async def api_agent_register(req: Dict[str, Any]):
        return agent_register(db, **req)

    @app.post("/api/agents/discover")
    async def api_agent_discover():
        """Scan PATH and register all found agents."""
        found = discover_agents()
        await ws_broadcast({"type": "agents_discovered", "agents": found})
        return {"discovered": len(found), "agents": found}

    @app.get("/api/agents/{name}/capabilities")
    async def api_agent_capabilities(name: str):
        caps = agent_capabilities(db, name)
        if caps:
            return caps
        raise HTTPException(404, f"Agent '{name}' not found")

    # ── Memory endpoints ────────────────────────────────────────

    @app.get("/api/memory/search")
    async def api_memory_search(q: str, category: str = "all", limit: int = 10):
        return {"results": memory_search(db, q, category, limit)}

    @app.post("/api/memory/add")
    async def api_memory_add(req: Dict[str, Any]):
        return memory_add(db, **req)

    # ── Session/Skill/Plugin/Subagent endpoints ──────────────────

    @app.get("/api/sessions")
    async def api_sessions(agent: Optional[str] = None, status: str = "completed", limit: int = 50):
        return {"sessions": session_list(db, agent, status, limit)}

    @app.get("/api/sessions/group/{group_id}")
    async def api_session_group_get(group_id: str):
        return {"sessions": session_group(db, group_id)}

    @app.get("/api/skills")
    async def api_skills(agent: Optional[str] = None):
        return {"skills": skill_list(db, agent)}

    @app.get("/api/subagents")
    async def api_subagents():
        return {"subagents": subagent_list(db)}

    @app.post("/api/subagents/define")
    async def api_subagent_define(req: Dict[str, Any]):
        return subagent_define(db, **req)

    @app.get("/api/plugins")
    async def api_plugins(agent: Optional[str] = None):
        return {"plugins": plugin_list(db, agent)}

    @app.get("/api/context")
    async def api_context():
        from agentd_core import build_context_block
        return {"context": build_context_block(db)}

    # ── WebSocket ────────────────────────────────────────────────

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws.accept()
        _ws_clients.append(ws)
        await ws.send_json({"type": "connected", "message": "agentd WebSocket connected"})
        try:
            while True:
                data = await ws.receive_text()
                # Client can send ping, we respond pong
                if data == "ping":
                    await ws.send_json({"type": "pong"})
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            if ws in _ws_clients:
                _ws_clients.remove(ws)


# ── CLI entry ─────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="agentd — unified cross-agent context layer")
    sub = parser.add_subparsers(dest="command", required=True)

    # serve
    serve_parser = sub.add_parser("serve", help="Start the HTTP+WebSocket daemon")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=9118)

    # discover
    sub.add_parser("discover", help="Discover agents on PATH")

    # context
    sub.add_parser("context", help="Show shared context block")

    # status
    sub.add_parser("status", help="Show agentd status")

    args = parser.parse_args()

    if args.command == "serve":
        if not HAS_FASTAPI:
            print("Error: fastapi and uvicorn required. Run: pip install fastapi uvicorn")
            sys.exit(1)
        ensure_home()
        db.open()
        found = discover_agents()
        print(f"agentd daemon starting on http://{args.host}:{args.port}")
        print(f"  Agents found: {', '.join(found.keys()) if found else 'none'}")
        print(f"  WebSocket: ws://{args.host}:{args.port}/ws")
        print(f"  API docs: http://{args.host}:{args.port}/docs")
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")

    elif args.command == "discover":
        ensure_home()
        db.open()
        found = discover_agents()
        if found:
            print(f"Found {len(found)} agents:")
            for name, info in found.items():
                print(f"  {name:15s} → {info['binary_path']}")
                print(f"  {'':15s}   version: {info['version'][:60]}")
                print(f"  {'':15s}   models: {', '.join(info['models_supported'])}")
        else:
            print("No agents found on PATH")
        db.close()

    elif args.command == "context":
        ensure_home()
        db.open()
        from agentd_core import build_context_block
        print(build_context_block(db) or "(no shared context)")
        db.close()

    elif args.command == "status":
        ensure_home()
        db.open()
        agents = agent_list(db)
        skills = skill_list(db)
        plugins = plugin_list(db)
        subs = subagent_list(db)
        sessions = session_list(db, limit=10)

        print(f"agentd v0.2.0")
        print(f"  Agents registered: {len(agents)}")
        print(f"  Skills installed:  {len(skills)}")
        print(f"  Plugins:           {len(plugins)}")
        print(f"  Subagents defined: {len(subs)}")
        print(f"  Recent sessions:   {len(sessions)}")
        print(f"  Active DAGs:       {len(_dags)}")

        if agents:
            print("\nAgents:")
            for a in agents:
                tools_count = len(json.loads(a.get("standard_tools", "[]")))
                print(f"  {a['name']:15s} [{a['status']}]  {tools_count} standard tools")
        db.close()


if __name__ == "__main__":
    main()
