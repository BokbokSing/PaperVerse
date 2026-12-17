"""agentd Plugin Loader — scan ~/.agentd/plugins/, register tools, make MCP-callable.

A plugin is a directory with a plugin.yaml:
  name: spotify
  version: 1.0.0
  tools:
    - name: tool_name
      description: "..."
      parameters: {type: object, properties: {...}}
      handler: command | python
      command: "shell command with ${arg} substitution"   # if handler=command
      function: "module.function"                          # if handler=python

Plugins are loaded once, tools become MCP tools available to ALL connected agents.
No per-agent installation needed.
"""

from __future__ import annotations

import json
import logging
import subprocess
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

AGENTD_PLUGINS = Path.home() / ".agentd" / "plugins"


def scan_plugins() -> List[Dict[str, Any]]:
    """Scan ~/.agentd/plugins/ for plugin.yaml files. Return list of plugin manifests."""
    plugins = []
    if not AGENTD_PLUGINS.is_dir():
        return plugins

    for plugin_dir in sorted(AGENTD_PLUGINS.iterdir()):
        if not plugin_dir.is_dir() or plugin_dir.name.startswith("."):
            continue
        yaml_file = plugin_dir / "plugin.yaml"
        if not yaml_file.exists():
            continue
        try:
            with open(yaml_file) as f:
                manifest = yaml.safe_load(f)
            if manifest and isinstance(manifest, dict):
                manifest["_plugin_dir"] = str(plugin_dir)
                plugins.append(manifest)
        except Exception as e:
            logger.warning("Failed to load plugin %s: %s", plugin_dir.name, e)

    return plugins


def register_plugin_tools(db: Any, manifest: Dict[str, Any]) -> int:
    """Register all tools from a plugin manifest into tool_registry (shared scope).

    Returns count of tools registered.
    """
    from agentd_core import tool_register

    plugin_name = manifest.get("name", "unknown")
    count = 0
    for tool_def in manifest.get("tools", []):
        tool_name = tool_def.get("name", "")
        if not tool_name:
            continue

        desc = tool_def.get("description", "")
        params = json.dumps(tool_def.get("parameters", {}))
        handler_type = tool_def.get("handler", "command")
        handler_value = tool_def.get("command") or tool_def.get("function") or ""

        tool_register(
            db,
            tool_name=tool_name,
            display_name=tool_name,
            description=desc,
            input_schema=params,
            scope="shared",
            source_agent=f"plugin:{plugin_name}",
            handler_type=handler_type,
            handler_value=handler_value,
        )
        count += 1

    return count


def load_all_plugins(db: Any) -> Dict[str, Any]:
    """Scan all plugins and register their tools. Called on agentd startup."""
    plugins = scan_plugins()
    total_tools = 0
    loaded = []
    for manifest in plugins:
        name = manifest.get("name", "?")
        count = register_plugin_tools(db, manifest)
        loaded.append({"name": name, "tools": count})
        total_tools += count

    return {"plugins_loaded": len(loaded), "tools_registered": total_tools, "plugins": loaded}


def execute_plugin_tool(tool_name: str, arguments: Dict[str, Any], db: Any) -> str:
    """Execute a plugin tool by looking it up in the tool_registry."""
    from agentd_core import tool_list
    tools = tool_list(db, scope="shared")
    tool = next((t for t in tools if t["tool_name"] == tool_name), None)
    if not tool:
        return json.dumps({"error": f"Tool '{tool_name}' not found"})

    handler_type = tool.get("handler_type", "command")
    handler_value = tool.get("handler_value", "")

    if handler_type == "command" and handler_value:
        cmd_str = handler_value
        for k, v in arguments.items():
            cmd_str = cmd_str.replace(f"${{{k}}}", str(v))
        try:
            result = subprocess.run(cmd_str, shell=True, capture_output=True, text=True, timeout=120)
            return json.dumps({"stdout": result.stdout.strip(), "exit_code": result.returncode})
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
