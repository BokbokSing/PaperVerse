#!/usr/bin/env python3
"""agentd MCP Server — unified cross-agent context layer.

Run: python3 ~/.agentd/mcp-server.py

Any MCP-compatible agent can connect:
  Claude Code:  claude mcp add agentd -- python3 ~/.agentd/mcp-server.py
  Hermes:       hermes mcp add agentd --command "python3 ~/.agentd/mcp-server.py"
  Codex:        codex mcp add agentd -- python3 ~/.agentd/mcp-server.py

Protocol: MCP (JSON-RPC 2.0 over stdio)
Tools exposed: memory, session, skill, plugin, subagent, agent, dag, context
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import traceback
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional

# ── path setup ─────────────────────────────────────────────────────
import os
sys.path.insert(0, str(__import__('pathlib').Path.home() / '.agentd'))

from agentd_core import (
    AgentdDB, ensure_home, build_context_block,
    memory_add, memory_search, session_list, session_group,
    identity_read, identity_write, preferences_read, preferences_write,
    skill_list, skill_register, skill_load, skill_promote,
    plugin_list, plugin_install, plugin_remove, plugin_toggle, plugin_promote,
    subagent_list, subagent_define, subagent_get,
    agent_list, agent_register, agent_capabilities, agent_heartbeat,
    sync_from_hermes,
    tool_register, tool_list, tool_promote,
    model_config_set, model_config_get,
)

# DAG engine — lazy
_dag_engine = None

def _dag():
    global _dag_engine
    if _dag_engine is None:
        import dag_engine
        _dag_engine = dag_engine
    return _dag_engine


# ── logging ─────────────────────────────────────────────────────────
logging.basicConfig(
    filename=str(__import__('pathlib').Path.home() / '.agentd' / 'server.log'),
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)
logger = logging.getLogger(__name__)

# ── MCP protocol ────────────────────────────────────────────────────

SERVER_NAME = "agentd"
SERVER_VERSION = "0.2.0"

CAPABILITIES = {
    "tools": {"listChanged": True},
    # Future: resources, prompts, logging
}

ALL_TOOLS = []

def _build_all_tools():
    """Dynamically build the ALL_TOOLS list. Avoids static definition bracket bugs."""
    tools = []
    
    # Memory
    tools.append({
        "name": "agentd_memory_add",
        "description": "Add a memory entry to agentd shared context. Visible to ALL agents.",
        "inputSchema": {"type": "object", "properties": {
            "content": {"type": "string", "description": "Memory content"},
            "category": {"type": "string", "enum": ["general", "project", "preference", "lesson"], "default": "general"},
            "tags": {"type": "array", "items": {"type": "string"}, "default": []},
            "importance": {"type": "integer", "minimum": 0, "maximum": 10, "default": 5},
        }, "required": ["content"]},
    })
    tools.append({
        "name": "agentd_memory_search",
        "description": "Search shared memory across all agents.",
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string"}, "category": {"type": "string", "enum": ["general", "project", "preference", "lesson", "all"], "default": "all"},
            "limit": {"type": "integer", "default": 10},
        }, "required": ["query"]},
    })
    # Identity
    tools.append({"name": "agentd_identity", "description": "Read or update the shared agent identity file.", "inputSchema": {"type": "object", "properties": {"content": {"type": "string"}}, "required": []}})
    tools.append({"name": "agentd_preferences", "description": "Read or update shared user preferences.", "inputSchema": {"type": "object", "properties": {"data": {"type": "object"}}, "required": []}})
    # Session
    tools.append({"name": "agentd_session_list", "description": "List historical sessions across ALL agents.", "inputSchema": {"type": "object", "properties": {"agent": {"type": "string"}, "status": {"type": "string", "enum": ["active", "completed", "archived"], "default": "completed"}, "limit": {"type": "integer", "default": 20}}, "required": []}})
    tools.append({"name": "agentd_session_group", "description": "Get all sessions in a group.", "inputSchema": {"type": "object", "properties": {"group_id": {"type": "string"}}, "required": ["group_id"]}})
    # Skill
    tools.append({"name": "agentd_skill_list", "description": "List installed skills.", "inputSchema": {"type": "object", "properties": {"agent": {"type": "string"}}, "required": []}})
    tools.append({"name": "agentd_skill_load", "description": "Load a skill's full content.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}})
    # Plugin
    tools.append({"name": "agentd_plugin_list", "description": "List installed plugins.", "inputSchema": {"type": "object", "properties": {"agent": {"type": "string"}}, "required": []}})
    tools.append({"name": "agentd_plugin_install", "description": "Install a plugin.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "version": {"type": "string"}, "plugin_type": {"type": "string", "default": "service"}, "config": {"type": "object", "default": {}}, "agent_compatibility": {"type": "array", "items": {"type": "string"}, "default": []}}, "required": ["name", "version"]}})
    tools.append({"name": "agentd_plugin_remove", "description": "Remove a plugin.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}})
    tools.append({"name": "agentd_plugin_toggle", "description": "Enable or disable a plugin.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "enabled": {"type": "boolean"}}, "required": ["name", "enabled"]}})
    # Subagent
    tools.append({"name": "agentd_subagent_list", "description": "List defined subagents.", "inputSchema": {"type": "object", "properties": {}, "required": []}})
    tools.append({"name": "agentd_subagent_define", "description": "Define a new subagent.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "description": {"type": "string"}, "agent": {"type": "string", "default": "claude-code"}, "model": {"type": "string", "default": "sonnet"}, "persona": {"type": "string"}, "tools_allowed": {"type": "array", "items": {"type": "string"}, "default": []}, "max_turns": {"type": "integer", "default": 50}}, "required": ["name", "description"]}})
    tools.append({"name": "agentd_subagent_get", "description": "Get a subagent's definition.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}})
    tools.append({"name": "agentd_subagent_invoke", "description": "Invoke a registered subagent by name.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "task": {"type": "string"}, "workdir": {"type": "string", "default": "."}}, "required": ["name", "task"]}})
    # Agent Registry
    tools.append({"name": "agentd_agent_list", "description": "List all registered agents.", "inputSchema": {"type": "object", "properties": {}, "required": []}})
    tools.append({"name": "agentd_agent_register", "description": "Register an agent.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "display_name": {"type": "string"}, "standard_tools": {"type": "array", "items": {"type": "string"}, "default": []}, "models_supported": {"type": "array", "items": {"type": "string"}, "default": []}, "mcp_endpoint": {"type": "string"}, "version": {"type": "string"}}, "required": ["name", "display_name"]}})
    tools.append({"name": "agentd_agent_capabilities", "description": "Get an agent's full capabilities.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}})
    # DAG
    tools.append({"name": "agentd_dag_create", "description": "Create a task dependency graph.", "inputSchema": {"type": "object", "properties": {"dag_id": {"type": "string"}, "tasks": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "description": {"type": "string"}, "depends_on": {"type": "array", "items": {"type": "string"}, "default": []}, "agent": {"type": "string", "default": "claude-code"}, "model": {"type": "string", "default": "sonnet"}, "persona": {"type": "string"}, "max_turns": {"type": "integer", "default": 50}, "max_retries": {"type": "integer", "default": 1}, "metadata": {"type": "object", "default": {}}, "output_schema": {"type": "string"}}, "required": ["id", "description"]}}, "workdir": {"type": "string", "default": "."}}, "required": ["dag_id", "tasks"]}})
    tools.append({"name": "agentd_dag_execute", "description": "Execute a DAG: topological sort, parallel waves, retry on failure.", "inputSchema": {"type": "object", "properties": {"dag_id": {"type": "string"}}, "required": ["dag_id"]}})
    tools.append({"name": "agentd_dag_status", "description": "Check DAG execution status.", "inputSchema": {"type": "object", "properties": {"dag_id": {"type": "string"}}, "required": ["dag_id"]}})
    tools.append({"name": "agentd_dag_from_plan", "description": "Parse a structured task plan into a DAG.", "inputSchema": {"type": "object", "properties": {"dag_id": {"type": "string"}, "plan": {"type": "string"}, "default_agent": {"type": "string", "default": "claude-code"}, "default_model": {"type": "string", "default": "sonnet"}, "workdir": {"type": "string", "default": "."}}, "required": ["dag_id", "plan"]}})
    # Deterministic domain ToolJobs. These are controlled by agentd, not by an LLM node.
    tools.append({"name": "agentd_provider_list", "description": "List and optionally probe isolated model providers.", "inputSchema": {"type": "object", "properties": {"probe": {"type": "boolean", "default": True}}, "required": []}})
    tools.append({"name": "agentd_tool_submit", "description": "Submit an idempotent ToolJob to an isolated model provider and bind it to an optional DAG node.", "inputSchema": {"type": "object", "properties": {"tool": {"type": "string"}, "tool_version": {"type": "string", "default": "1.0.0"}, "idempotency_key": {"type": "string"}, "client_request_id": {"type": "string"}, "provider_id": {"type": "string"}, "dag_id": {"type": "string"}, "dag_node_id": {"type": "string"}, "inputs": {"type": "object", "default": {}}, "parameters": {"type": "object", "default": {}}, "timeout_seconds": {"type": "number", "default": 21600}}, "required": ["tool", "idempotency_key"]}})
    tools.append({"name": "agentd_tool_status", "description": "Refresh and return a ToolJob plus its verified ArtifactRefs.", "inputSchema": {"type": "object", "properties": {"job_id": {"type": "string"}, "refresh": {"type": "boolean", "default": True}}, "required": ["job_id"]}})
    tools.append({"name": "agentd_tool_cancel", "description": "Cancel a ToolJob at its provider.", "inputSchema": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]}})
    tools.append({"name": "agentd_artifact_get", "description": "Resolve an ArtifactRef registered by a completed ToolJob.", "inputSchema": {"type": "object", "properties": {"artifact_id": {"type": "string"}}, "required": ["artifact_id"]}})
    # Plugin Install
    tools.append({"name": "agentd_plugin_install_mcp", "description": "Install plugin from MCP server. Discovers tools via tools/list.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "command": {"type": "string"}, "args": {"type": "array", "items": {"type": "string"}, "default": []}, "env": {"type": "object", "default": {}}}, "required": ["name", "command"]}})
    tools.append({"name": "agentd_plugin_install_dir", "description": "Install plugin from local directory.", "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}})
    # Tool Registry
    tools.append({"name": "agentd_tool_register", "description": "Register an external tool.", "inputSchema": {"type": "object", "properties": {"tool_name": {"type": "string"}, "display_name": {"type": "string", "default": ""}, "description": {"type": "string", "default": ""}, "input_schema": {"type": "string", "default": "{}"}, "scope": {"type": "string", "enum": ["user", "shared"], "default": "user"}, "source_agent": {"type": "string", "default": ""}}, "required": ["tool_name"]}})
    tools.append({"name": "agentd_tool_list", "description": "List registered tools.", "inputSchema": {"type": "object", "properties": {"scope": {"type": "string", "enum": ["user", "shared", "all"], "default": "all"}}, "required": []}})
    tools.append({"name": "agentd_tool_promote", "description": "Promote a private tool to shared.", "inputSchema": {"type": "object", "properties": {"tool_name": {"type": "string"}}, "required": ["tool_name"]}})
    # Model Config
    tools.append({"name": "agentd_model_set", "description": "Configure a shared model connection. sandbox=True for OpenShell isolation.", "inputSchema": {"type": "object", "properties": {"model_name": {"type": "string"}, "display_name": {"type": "string", "default": ""}, "env_vars": {"type": "object", "default": {}}, "config_files": {"type": "object", "default": {}}, "sandbox": {"type": "boolean", "default": True}}, "required": ["model_name"]}})
    tools.append({"name": "agentd_model_get", "description": "Get model config for an agent.", "inputSchema": {"type": "object", "properties": {"agent_name": {"type": "string"}}, "required": ["agent_name"]}})
    # Promote
    tools.append({"name": "agentd_plugin_promote", "description": "Promote a plugin and its tools to shared.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}})
    tools.append({"name": "agentd_skill_promote", "description": "Promote a skill to shared scope.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}})
    tools.append({"name": "agentd_subagent_promote", "description": "Promote a subagent to shared.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}})
    # Hermes Sync
    tools.append({"name": "agentd_sync_hermes", "description": "Scan Hermes directories and sync skills/plugins.", "inputSchema": {"type": "object", "properties": {}, "required": []}})
    # Context
    tools.append({"name": "agentd_context", "description": "Get full shared context block for system prompt injection.", "inputSchema": {"type": "object", "properties": {}, "required": []}})
    
    return tools

ALL_TOOLS = _build_all_tools()



# ── tool dispatch ───────────────────────────────────────────────────

class AgentdServer:
    """MCP Server wrapping all agentd functionality."""

    def __init__(self):
        self.db = AgentdDB()
        self.db.open()
        self._dags: Dict[str, Any] = {}
        self._dag_threads: Dict[str, threading.Thread] = {}
        self._dag_lock = threading.RLock()
        from domain_jobs import DomainJobController
        self.domain_jobs = DomainJobController()

        # Scan all agentd directories and register everything on startup
        from registry_scanner import scan_all
        scan_all(self.db)
        self._reload_shared_tools()

    def _reload_shared_tools(self) -> None:
        """Load shared tools from DB and build their MCP schemas."""
        from agentd_core import tool_list
        self._shared_tools = tool_list(self.db, scope="shared")

    def _build_dynamic_tool_schemas(self) -> List[Dict[str, Any]]:
        """Build MCP tool schemas from shared tool registry entries."""
        schemas = []
        for t in self._shared_tools:
            try:
                input_schema = json.loads(t["input_schema"])
            except (json.JSONDecodeError, TypeError):
                input_schema = {"type": "object", "properties": {}}
            schemas.append({
                "name": t["tool_name"],
                "description": t["description"] or t["display_name"] or t["tool_name"],
                "inputSchema": input_schema,
            })
        return schemas

    def _handle_dynamic_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Execute a shared tool from the registry."""
        tool = next((t for t in self._shared_tools if t["tool_name"] == tool_name), None)
        if not tool:
            return json.dumps({"error": f"Tool '{tool_name}' not found"})

        handler_type = tool.get("handler_type", "command")
        handler_value = tool.get("handler_value", "")

        if handler_type == "command" and handler_value:
            import subprocess as _sp, os as _os
            try:
                # Substitute $ARG references in the command
                cmd_str = handler_value
                for k, v in arguments.items():
                    cmd_str = cmd_str.replace(f"${{{k}}}", str(v))
                result = _sp.run(cmd_str, shell=True, capture_output=True, text=True, timeout=120)
                return json.dumps({"stdout": result.stdout[:2000], "stderr": result.stderr[:500],
                                   "exit_code": result.returncode})
            except Exception as e:
                return json.dumps({"error": str(e)})

        elif handler_type == "python" and handler_value:
            try:
                mod_name, func_name = handler_value.rsplit(".", 1)
                import importlib
                mod = importlib.import_module(mod_name)
                func = getattr(mod, func_name)
                result = func(**arguments)
                return json.dumps(result) if not isinstance(result, str) else result
            except Exception as e:
                return json.dumps({"error": str(e)})

        return json.dumps({"error": f"No handler for '{tool_name}'"})

    def handle_request(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process a single JSON-RPC request. Returns response dict or None for notifications."""
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params", {})

        if method == "initialize":
            return self._respond(req_id, {
                "protocolVersion": "2024-11-05",
                "capabilities": CAPABILITIES,
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            })

        if method == "notifications/initialized":
            return None  # No response for notifications

        if method == "tools/list":
            dynamic = self._build_dynamic_tool_schemas()
            return self._respond(req_id, {"tools": ALL_TOOLS + dynamic})

        if method == "tools/call":
            tool_name = params.get("name", "")
            arguments = params.get("arguments", {})
            try:
                result = self._dispatch(tool_name, arguments)
                return self._respond(req_id, {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]
                })
            except Exception as exc:
                logger.exception("Tool error: %s", tool_name)
                return self._respond(req_id, {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                })

        if method == "resources/list":
            return self._respond(req_id, {"resources": []})

        if method == "prompts/list":
            return self._respond(req_id, {"prompts": []})

        if method == "ping":
            return self._respond(req_id, {})

        logger.warning("Unknown method: %s", method)
        return self._respond(req_id, {"error": f"Unknown method: {method}"})

    def _respond(self, req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _dispatch(self, tool_name: str, args: Dict[str, Any]) -> Any:
        """Route tool call to the correct handler."""
        # ── Memory ──
        if tool_name == "agentd_memory_add":
            return memory_add(self.db, **args)
        if tool_name == "agentd_memory_search":
            return {"results": memory_search(self.db, **args)}

        # ── Identity ──
        if tool_name == "agentd_identity":
            if "content" in args and args["content"]:
                identity_write(args["content"])
                return {"status": "updated"}
            return {"identity": identity_read()}
        if tool_name == "agentd_preferences":
            if "data" in args and args["data"]:
                preferences_write(args["data"])
                return {"status": "updated"}
            return {"preferences": preferences_read()}

        # ── Session ──
        if tool_name == "agentd_session_list":
            return {"sessions": session_list(self.db, **args)}
        if tool_name == "agentd_session_group":
            return {"sessions": session_group(self.db, args["group_id"])}

        # ── Skill ──
        if tool_name == "agentd_skill_list":
            return {"skills": skill_list(self.db, args.get("agent"))}
        if tool_name == "agentd_skill_load":
            content = skill_load(args["name"])
            if content:
                return {"name": args["name"], "content": content}
            return {"error": f"Skill '{args['name']}' not found"}

        # ── Plugin ──
        if tool_name == "agentd_plugin_list":
            return {"plugins": plugin_list(self.db, args.get("agent"))}
        if tool_name == "agentd_plugin_install":
            return plugin_install(self.db, **args)
        if tool_name == "agentd_plugin_install_mcp":
            from plugin_installer import install_mcp_server
            result = install_mcp_server(self.db, **args)
            self._reload_shared_tools()
            return result
        if tool_name == "agentd_plugin_install_dir":
            from plugin_installer import install_from_dir
            result = install_from_dir(self.db, args["path"])
            self._reload_shared_tools()
            return result
        if tool_name == "agentd_plugin_remove":
            return plugin_remove(self.db, args["name"])
        if tool_name == "agentd_plugin_toggle":
            return plugin_toggle(self.db, args["name"], args["enabled"])

        # ── Subagent ──
        if tool_name == "agentd_subagent_list":
            return {"subagents": subagent_list(self.db)}
        if tool_name == "agentd_subagent_define":
            return subagent_define(self.db, **args)
        if tool_name == "agentd_subagent_get":
            sub = subagent_get(self.db, args["name"])
            return sub if sub else {"error": f"Subagent '{args['name']}' not found"}

        # ── Agent Registry ──
        if tool_name == "agentd_agent_list":
            return {"agents": agent_list(self.db)}
        if tool_name == "agentd_agent_register":
            return agent_register(self.db, **args)
        if tool_name == "agentd_agent_capabilities":
            caps = agent_capabilities(self.db, args["name"])
            return caps if caps else {"error": f"Agent '{args['name']}' not registered"}

        # ── Subagent Invoke ──
        if tool_name == "agentd_subagent_invoke":
            return self._handle_subagent_invoke(args)

        # ── DAG ──
        if tool_name == "agentd_dag_create":
            return self._dag_create(args)
        if tool_name == "agentd_dag_execute":
            return self._dag_execute(args)
        if tool_name == "agentd_dag_status":
            return self._dag_status(args)
        if tool_name == "agentd_dag_from_plan":
            return self._dag_from_plan(args)

        # ── Domain ToolJobs / isolated providers ──
        if tool_name == "agentd_provider_list":
            return self.domain_jobs.providers(probe=bool(args.get("probe", True)))
        if tool_name == "agentd_tool_submit":
            return self.domain_jobs.submit(args)
        if tool_name == "agentd_tool_status":
            return self.domain_jobs.status(args["job_id"], refresh=bool(args.get("refresh", True)))
        if tool_name == "agentd_tool_cancel":
            return self.domain_jobs.cancel(args["job_id"])
        if tool_name == "agentd_artifact_get":
            return self.domain_jobs.artifact(args["artifact_id"])

        # ── Tool Registry ──
        if tool_name == "agentd_tool_register":
            result = tool_register(self.db, **args)
            return {"registered": result}
        if tool_name == "agentd_tool_list":
            return {"tools": tool_list(self.db, scope=args.get("scope", "all"))}
        if tool_name == "agentd_tool_promote":
            result = tool_promote(self.db, args["tool_name"], args.get("source_agent", ""))
            self._reload_shared_tools()  # refresh MCP tool list
            return result

        # Dynamic shared tools — dispatched by name
        if tool_name in [t["tool_name"] for t in self._shared_tools]:
            return self._handle_dynamic_tool(tool_name, args)

        # ── Backend Config ──
        if tool_name == "agentd_model_set":
            return model_config_set(self.db, **args)
        if tool_name == "agentd_model_get":
            cfg = model_config_get(self.db, args["agent_name"])
            return cfg if cfg else {"error": f"No config for {args['agent_name']}"}

        # ── Promote ──
        if tool_name == "agentd_plugin_promote":
            result = plugin_promote(self.db, args["name"])
            self._reload_shared_tools()
            return result
        if tool_name == "agentd_skill_promote":
            return skill_promote(self.db, args["name"])
        if tool_name == "agentd_subagent_promote":
            self.db.execute("UPDATE subagent_registry SET scope='shared' WHERE name=? AND scope='user'", (args["name"],))
            self.db.commit()
            return {"status": "promoted", "name": args["name"], "scope": "shared"}

        # ── Hermes Sync ──
        if tool_name == "agentd_sync_hermes":
            return sync_from_hermes(self.db)

        # ── Context ──
        if tool_name == "agentd_context":
            return {"context": build_context_block(self.db)}

        raise ValueError(f"Unknown tool: {tool_name}")

    # ── Subagent invoke handler ────────────────────────────────────

    def _handle_subagent_invoke(self, args: Dict[str, Any]) -> str:
        """Invoke a registered subagent by name."""
        name = args["name"]
        task = args["task"]
        workdir = args.get("workdir", ".")

        sub = subagent_get(self.db, name)
        if not sub:
            return json.dumps({"error": f"Subagent '{name}' not found. Use agentd_subagent_define to create it."})

        # Build command
        agent_name = sub["agent"]
        model = sub["model"]
        persona = sub.get("persona")
        tools_allowed = json.loads(sub.get("tools_allowed", "[]"))
        max_turns = sub.get("max_turns", 50)

        # Translate tool names for the target agent
        from translator import get_translator
        t = get_translator()
        context = t.agent_prompt_context(agent_name)
        translated_task = t.translate_task(task, agent_name)

        # Build system prompt with persona + tool restrictions
        system_parts = []
        if persona:
            system_parts.append(f"You are a {persona}.")
        if tools_allowed:
            native_tools = t.translate_list(tools_allowed, agent_name)
            system_parts.append(f"You may ONLY use these tools: {', '.join(native_tools)}.")
        system_parts.append("Complete the task and return your result. Do not ask questions — just do it.")
        system_parts.append(context)

        system_prompt = "\n\n".join(system_parts)

        # Build CLI command
        if agent_name == "claude-code":
            cmd = ["claude", "-p", translated_task,
                   "--model", model,
                   "--output-format", "text",
                   "--max-turns", str(max_turns),
                   "--permission-mode", "bypassPermissions",
                   "--append-system-prompt", system_prompt]
        elif agent_name == "hermes":
            cmd = ["hermes", "chat", "-q", translated_task,
                   "--yolo"]
        elif agent_name == "codex":
            cmd = ["codex", "exec", translated_task]
        elif agent_name == "opencode":
            cmd = ["opencode", "run", translated_task]
        else:
            return json.dumps({"error": f"Unknown agent: {agent_name}"})

        # Inject backend config (OpenShell providers handle auth)
        import os as _os, subprocess as _sp
        from agentd_core import model_config_apply
        env = _os.environ.copy()
        env.update(model_config_apply(agent_name, workdir=workdir))

        try:
            result = _sp.run(cmd, cwd=workdir, capture_output=True, text=True,
                           stdin=_sp.DEVNULL, env=env, timeout=max_turns * 60)
            return json.dumps({
                "subagent": name,
                "agent": agent_name,
                "model": model,
                "exit_code": result.returncode,
                "output": result.stdout[:2000] if result.stdout else "",
                "error": result.stderr[:500] if result.stderr else "",
            })
        except Exception as e:
            return json.dumps({"error": str(e)})

    # ── DAG handlers ────────────────────────────────────────────────

    def _dag_create(self, args: Dict[str, Any]) -> Dict[str, Any]:
        dag = _dag()
        dag_id = args["dag_id"]
        nodes = []
        for t in args["tasks"]:
            nodes.append(dag.DAGNode(
                id=t["id"], description=t["description"],
                agent=t.get("agent", "claude-code"), model=t.get("model", "sonnet"),
                persona=t.get("persona"), depends_on=t.get("depends_on", []),
                workdir=args.get("workdir", "."),
                max_turns=t.get("max_turns", 50), max_retries=t.get("max_retries", 1),
                condition=t.get("condition"), on_success=t.get("on_success"),
                on_failure=t.get("on_failure"), loop_back_to=t.get("loop_back_to"),
                max_iterations=t.get("max_iterations", 3),
                require_approval=t.get("require_approval", False),
                compensate=t.get("compensate"), estimated_cost_usd=t.get("estimated_cost_usd", 0.0),
                output_schema=t.get("output_schema"), expand_tasks=t.get("expand_tasks"),
                metadata=dict(t.get("metadata") or {}),
            ))

        # Validate
        node_ids = {n.id for n in nodes}
        for n in nodes:
            for dep in n.depends_on:
                if dep not in node_ids:
                    return {"error": f"Node '{n.id}' depends on unknown '{dep}'"}

        # Cycle check
        indegree = {n.id: len(n.depends_on) for n in nodes}
        downstream = defaultdict(list)
        for n in nodes:
            for dep in n.depends_on:
                downstream[dep].append(n.id)
        queue = deque(nid for nid, deg in indegree.items() if deg == 0)
        seen = 0
        while queue:
            nid = queue.popleft(); seen += 1
            for child in downstream.get(nid, []):
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        if seen != len(nodes):
            return {"error": "DAG contains a cycle"}

        state = dag.DAGState(
            nodes={n.id: n for n in nodes}, edges=dict(downstream),
            indegree={n.id: len(n.depends_on) for n in nodes}, group_id=dag_id,
        )
        with self._dag_lock:
            self._dags[dag_id] = state
        return {"dag_id": dag_id, "total_nodes": len(nodes),
                "nodes": [{"id": n.id, "description": n.description, "agent": n.agent,
                           "model": n.model, "depends_on": n.depends_on} for n in nodes]}

    def _dag_execute(self, args: Dict[str, Any]) -> Dict[str, Any]:
        dag = _dag()
        dag_id = args["dag_id"]

        with self._dag_lock:
            state = self._dags.get(dag_id)
            if not state:
                return {"error": f"DAG '{dag_id}' not found"}

            # If already executing, return current progress
            if dag_id in self._dag_threads and self._dag_threads[dag_id].is_alive():
                return {"dag_id": dag_id, "status": "running",
                        "summary": state.summary(),
                        "message": "Already executing. Use agentd_dag_status for progress."}

        # Agent env is empty — OpenShell providers handle auth injection
        agent_env: Dict[str, Dict[str, str]] = {}

        # Start background execution — return immediately
        nodes = list(state.nodes.values())

        def _bg_execute():
            logger.info("DAG background thread STARTED for %s with %d nodes", dag_id, len(nodes))
            try:
                final_state = dag.execute_dag(nodes, agent_env=agent_env, group_id=dag_id)
                logger.info("DAG background thread COMPLETED for %s", dag_id)
                with self._dag_lock:
                    self._dags[dag_id] = final_state
            except Exception as e:
                logger.exception("DAG background execution failed: %s", dag_id)
                with self._dag_lock:
                    for n in nodes:
                        if n.status == "pending":
                            n.status = "failed"
                            n.error = str(e)
                logger.info("DAG background thread FAILED for %s: %s", dag_id, e)

        thread = threading.Thread(target=_bg_execute, daemon=False)
        with self._dag_lock:
            self._dag_threads[dag_id] = thread
        thread.start()  # ACTUALLY START THE THREAD

        return {"dag_id": dag_id, "status": "started",
                "total_nodes": len(nodes),
                "message": "DAG running in background. Poll agentd_dag_status for progress."}

    def _dag_status(self, args: Dict[str, Any]) -> Dict[str, Any]:
        with self._dag_lock:
            state = self._dags.get(args["dag_id"])
            if not state:
                return {"error": f"DAG '{args['dag_id']}' not found"}
            thread = self._dag_threads.get(args["dag_id"])
            is_running = thread.is_alive() if thread else False
        return {"dag_id": args["dag_id"],
                "is_running": is_running,
                "summary": state.summary()}

    def _dag_from_plan(self, args: Dict[str, Any]) -> Dict[str, Any]:
        dag = _dag()
        nodes = dag.dag_from_plan(
            args["plan"], agent=args.get("default_agent", "claude-code"),
            model=args.get("default_model", "sonnet"),
        )
        if not nodes:
            return {"error": "No valid tasks parsed from plan"}
        return self._dag_create({
            "dag_id": args["dag_id"],
            "tasks": [{"id": n.id, "description": n.description, "agent": n.agent,
                       "model": n.model, "persona": n.persona,
                       "depends_on": n.depends_on, "max_turns": n.max_turns,
                       "max_retries": n.max_retries,
                       "condition": n.condition, "on_success": n.on_success,
                       "on_failure": n.on_failure, "loop_back_to": n.loop_back_to,
                       "max_iterations": n.max_iterations,
                       "require_approval": n.require_approval,
                       "compensate": n.compensate, "estimated_cost_usd": n.estimated_cost_usd,
                       "output_schema": n.output_schema, "expand_tasks": n.expand_tasks} for n in nodes],
            "workdir": args.get("workdir", "."),
        })

    def shutdown(self) -> None:
        self.db.close()


# ── main ────────────────────────────────────────────────────────────

def main():
    """Run agentd as an MCP server over stdio."""
    server = AgentdServer()
    logger.info("agentd MCP server started")

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
                response = server.handle_request(request)
                if response is not None:
                    sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
            except json.JSONDecodeError:
                logger.warning("Invalid JSON: %s", line[:100])
            except Exception:
                logger.exception("Unhandled error processing request")
                traceback.print_exc(file=sys.stderr)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        logger.info("agentd MCP server stopped")


if __name__ == "__main__":
    main()
